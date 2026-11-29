"""Wall time of a CP prefill (flash_kda.replay_cp, state relay) against the same prefill on one GPU.

torchrun --standalone --nproc-per-node=<G> benchmarks/bench_replay_cp.py [--mods c16 c64] [--heads 12] \
    [--shapes 1x196608 8x8192] [--reps 10] [--aligned]

For each P in 1, 2, 4, 8 (<= G; ranks 0..P-1) every sequence is cut into P even spans (offsets not chunk-aligned unless
--aligned) and rank r runs replay_cp.prefill on its spans. Time = common start (barrier) to the end of the last rank's
work (synchronize + barrier), median over --reps; P = 1 is the plain prefill of the whole sequences on one GPU. Also one
relay hop (send + recv of the relay buffer between ranks 0 and 1, median of a ping-pong). Rank 0 prints the table.
"""
import argparse
import datetime
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
import cp_helpers as T  # noqa: E402
from flash_kda import replay_cp as CP  # noqa: E402


def spans_of(L, P, C, aligned):
    if not aligned:
        return T.even_spans(L, P)
    chunks = (L + C - 1) // C
    b = [min(L, C * (chunks * i // P)) for i in range(P)] + [L]
    return [b[i + 1] - b[i] for i in range(P)]


def bench_cp(m, H, N, L, P, group, rank, reps, aligned):
    """Median wall time (ms) of one CP prefill of N sequences of L tokens over ranks 0..P-1."""
    p = T.make_params(H)
    sp = spans_of(L, P, m.C, aligned)
    T_local = N * sp[rank]
    x = T.make_tokens(T_local, H, seed=rank)
    cu_h = [n * sp[rank] for n in range(N + 1)]
    cu = torch.tensor(cu_h, dtype=torch.int64, device="cuda")
    out = torch.empty(1, T_local, H, T.D, dtype=torch.bfloat16, device="cuda")
    st = m.alloc(N, H)
    times = []
    for it in range(reps + 2):
        for t in st._tensors():
            t.zero_()
        torch.cuda.synchronize()
        dist.barrier(group)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        CP.prefill(x["q"][None], x["k"][None], x["v"][None], x["g"][None], x["beta"][None], p["scale"], out,
                   p["A_log"], p["dt_bias"], p["lower_bound"], st, cu_seqlens=cu, group=group)
        torch.cuda.synchronize()
        dist.barrier(group)
        torch.cuda.synchronize()
        if it >= 2:
            times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def bench_hop(m, H, N, rank, reps=50):
    """Median one-way time (us) of one relay hop (send + recv of the relay buffer) between ranks 0 and 1."""
    st = m.alloc(N, H)
    buf = CP.pack_state(st)
    times = []
    for it in range(reps + 5):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if rank == 0:
            dist.send(buf, dst=1)
            dist.recv(buf, src=1)
        else:
            dist.recv(buf, src=0)
            dist.send(buf, dst=0)
        torch.cuda.synchronize()
        if it >= 5:
            times.append((time.perf_counter() - t0) * 1e6 / 2)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mods", nargs="+", default=list(T.MODS))
    ap.add_argument("--heads", type=int, nargs="+", default=[12])
    ap.add_argument("--shapes", nargs="+", default=["1x196608", "1x32768", "8x8192"])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--aligned", action="store_true")
    args = ap.parse_args()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=10), device_id=torch.device("cuda", local))
    rank, world = dist.get_rank(), dist.get_world_size()
    sizes = [P for P in (1, 2, 4, 8) if P <= world]
    groups = {P: dist.new_group(list(range(P))) for P in sizes}
    rows = []
    for mod in args.mods:
        m = T.Mod(mod)
        for H in args.heads:
            for shape in args.shapes:
                N, L = (int(s) for s in shape.split("x"))
                res = {}
                for P in sizes:
                    if rank < P:
                        res[P] = bench_cp(m, H, N, L, P, groups[P], rank, args.reps, args.aligned)
                    dist.barrier()
                hop = None
                if world >= 2:
                    if rank < 2:
                        hop = bench_hop(m, H, N, rank)
                    dist.barrier()
                rows.append((mod, H, shape, res, hop, CP.state_nbytes(m.alloc(1, H), N)))
                torch.cuda.empty_cache()
    if rank == 0:
        head = "| module | H | N x L | " + " | ".join(f"P={P} ms" for P in sizes) + " | " + \
            " | ".join(f"P={P}/P=1" for P in sizes[1:]) + " | hop bytes | hop us |"
        print(head)
        print("|" + "---|" * (head.count("|") - 1))
        for mod, H, shape, res, hop, nb in rows:
            cells = [f"{res[P]:.3f}" for P in sizes] + [f"{res[P] / res[1]:.3f}" for P in sizes[1:]]
            print(f"| {mod} | {H} | {shape} | " + " | ".join(cells) + f" | {nb} | " +
                  (f"{hop:.1f}" if hop is not None else "-") + " |")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
