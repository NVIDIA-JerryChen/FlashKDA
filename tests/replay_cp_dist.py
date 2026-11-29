"""flash_kda.replay_cp over NCCL:  torchrun --standalone --nproc-per-node=<G> tests/replay_cp_dist.py   (G >= 2)

For every group size P = 2 .. G (ranks 0..P-1) and both modules (c16 = flash_kda.replay, c64 = flash_kda.replay64),
every rank builds the same inputs (seeded), computes the single-GPU references itself, runs replay_cp.prefill on its own
spans and checks bit for bit: its outputs (against ONE flash_kda.fwd / fwd64 call over each whole sequence) and, on the
last chain rank, the final states and the decode outputs after them. Chains: 0..P-1, P-1..0, a random permutation,
zigzag (two passes). Then send_state / recv_state move the final states to the first chain rank, which decodes them to
the same bits. A failed check is recorded, not raised, so every rank keeps the same communication pattern.
Prints the failures and one summary line per run; exit code 1 on any failure.
"""
import argparse
import datetime
import os
import random
import sys
import traceback

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp_helpers as T  # noqa: E402
from flash_kda import replay_cp as CP  # noqa: E402

dev = "cuda"


class Checks:
    def __init__(self, rank):
        self.rank, self.ok, self.failed = rank, 0, []

    def __call__(self, what, fn):
        try:
            fn()
            self.ok += 1
        except AssertionError as e:
            self.failed.append(f"[rank {self.rank}] {what}: {e}")


def _reference(m, p, x, prefix=None):
    H = x["q"].shape[1]
    full = x if prefix is None else T.cat_tokens([prefix, x])
    Tf, Tx = full["q"].shape[0], x["q"].shape[0]
    ref_out = m.spec(full, p)[0][Tf - Tx:] if Tf else torch.empty(0, H, T.D, dtype=torch.bfloat16, device=dev)
    st = m.alloc(1, H)
    if prefix is not None:
        m.prefill1(prefix, p, st)
    m.prefill1(x, p, st)
    return ref_out, st


def _decode_check(check, m, p, st, slots, refs, H, steps, seed, tag):
    N = len(slots)
    for s in range(steps):
        tok = T.make_tokens(N, H, seed=10_000 * seed + s)
        got = m.decode(tok, p, st, slots)
        for n in range(N):
            ref = m.decode(T.slice_tokens(tok, n, n + 1), p, refs[n][1], [0])
            check(f"{tag} decode step {s} seq {n}", lambda: T.assert_bitwise(got[n:n + 1], ref, "decode"))


def case(check, m, group, P, rank, order, H, lens, pre, seed, host_plan, move_state, tag):
    """One CP call over ``group`` (ranks 0..P-1, chain ``order``) for sequences of lengths ``lens``; ``pre`` = earlier
    context held by the first chain rank before the call."""
    C = m.C
    rng = random.Random(seed)
    N = len(lens)
    pool = N + 3
    p = T.make_params(H, seed=seed)
    seqs = [T.make_tokens(L, H, seed=seed * 100 + n) for n, L in enumerate(lens)]
    prefixes = [T.make_tokens(c, H, seed=seed * 100 + 50 + n) for n, c in enumerate(pre)]
    spans = [T.random_spans(L, P, C, rng) for L in lens]
    slots = [rng.sample(range(pool), N) for _ in range(P)]
    j = order.index(rank)
    st = m.alloc(pool, H)
    if j == 0:
        for n in range(N):
            m.prefill1(prefixes[n], p, st, slot=slots[rank][n])
    xl, cu_h, offs = T.rank_inputs(seqs, spans, j)
    ctx = [c + o for c, o in zip(pre, offs)] if host_plan else None
    out = T.cp_call(m, p, xl, cu_h, st, slots[rank], ctx=ctx, group=group, chain=order)
    refs = [_reference(m, p, seqs[n], prefixes[n]) for n in range(N)]
    for n in range(N):
        a, b = offs[n], offs[n] + spans[n][j]
        check(f"{tag} outputs seq {n} span [{a},{b})",
              lambda: T.assert_bitwise(out[cu_h[n]:cu_h[n + 1]], refs[n][0][a:b], "outputs"))
    last, first = order[-1], order[0]
    if rank == last:
        for n in range(N):
            check(f"{tag} final state seq {n}",
                  lambda: T.assert_slot_equivalent(st, slots[rank][n], refs[n][1], 0, "final state"))
    if move_state and P > 1:
        # the final states travel from the last chain rank to the first one (fresh slots there) and decode there
        if rank == last:
            CP.send_state(st, first, slot_ids=slots[rank], group=group)
        elif rank == first:
            fresh = m.alloc(pool, H)
            dst = list(range(pool - N, pool))
            CP.recv_state(fresh, last, slot_ids=dst, group=group)
            _decode_check(check, m, p, fresh, dst, refs, H, steps=C + 3, seed=seed, tag=f"{tag} moved")
    elif rank == last:
        _decode_check(check, m, p, st, slots[rank], refs, H, steps=C + 3, seed=seed, tag=tag)


def zigzag(check, m, group, P, rank, H, lens, seed, tag):
    """Rank r owns pieces r and 2P-1-r of every sequence: chain 0..P-1 over the first halves, then P-1..0."""
    C = m.C
    rng = random.Random(seed)
    N = len(lens)
    p = T.make_params(H, seed=seed)
    seqs = [T.make_tokens(L, H, seed=seed * 100 + n) for n, L in enumerate(lens)]
    pieces = [T.random_spans(L, 2 * P, C, rng) for L in lens]
    first = [pc[:P] for pc in pieces]
    second = [pc[P:] for pc in pieces]
    rest = [T.slice_tokens(x, sum(f), x["q"].shape[0]) for x, f in zip(seqs, first)]
    st = m.alloc(N, H)
    outs = []
    for half_seqs, half_spans, order in ((seqs, first, list(range(P))), (rest, second, list(range(P - 1, -1, -1)))):
        j = order.index(rank)
        xl, cu_h, offs = T.rank_inputs(half_seqs, half_spans, j)
        outs.append((T.cp_call(m, p, xl, cu_h, st, None, group=group, chain=order), cu_h, offs, j))
    for n in range(N):
        ref_out, ref_st = _reference(m, p, seqs[n])
        for half, (o, cu_h, offs, j) in enumerate(outs):
            base = 0 if half == 0 else sum(first[n])
            sp = (first if half == 0 else second)[n][j]
            a = base + offs[n]
            check(f"{tag} outputs seq {n} half {half}",
                  lambda: T.assert_bitwise(o[cu_h[n]:cu_h[n + 1]], ref_out[a:a + sp], "outputs"))
        if rank == 0:
            check(f"{tag} final state seq {n}", lambda: T.assert_slot_equivalent(st, n, ref_st, 0, "final state"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=int, nargs="+", default=[4, 12, 96])
    ap.add_argument("--mods", nargs="+", default=list(T.MODS))
    args = ap.parse_args()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=5), device_id=torch.device("cuda", local))
    rank, world = dist.get_rank(), dist.get_world_size()
    check = Checks(rank)
    groups = {P: dist.new_group(list(range(P))) for P in range(2, world + 1)}   # every process creates every group
    try:
        for P, group in groups.items():
            if rank >= P:
                continue
            perm = random.Random(1000 + P).sample(range(P), P)
            for mod in args.mods:
                m = T.Mod(mod)
                C = m.C
                for H in args.heads:
                    small = H >= 64
                    lens = [3 * C + 5, C - 1] if small else [0, 1, C + 1, 9 * C + 7, 40 * C + 3]
                    pre = [C + 2, 0] if small else [0, 3, 0, C + 2, 1]
                    for oi, order in enumerate((list(range(P)), list(range(P - 1, -1, -1)), perm)):
                        for host_plan in (False, True):
                            tag = f"P={P} {mod} H={H} chain={order} host={int(host_plan)}"
                            case(check, m, group, P, rank, order, H, lens, pre, seed=17 * P + 5 * oi + host_plan,
                                 host_plan=host_plan, move_state=(oi == 2), tag=tag)
                    zigzag(check, m, group, P, rank, H, lens=[2 * P * C + 9, 3 * C], seed=31 * P + H,
                           tag=f"P={P} {mod} H={H} zigzag")
            torch.cuda.synchronize()
    except Exception:
        check.failed.append(f"[rank {rank}] exception:\n{traceback.format_exc()}")
    torch.cuda.synchronize()
    for msg in check.failed[:20]:
        print(msg, flush=True)
    t = torch.tensor([check.ok, len(check.failed)], dtype=torch.int64, device=dev)
    dist.all_reduce(t)
    if rank == 0:
        print(f"replay_cp_dist: world={world} checks passed={int(t[0])} failed={int(t[1])}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(1 if int(t[1]) else 0)


if __name__ == "__main__":
    main()
