"""Bitwise tests of flash_kda.replay_cp (context parallelism = exact relay of the replay state), for chunk 16
(flash_kda.replay) and chunk 64 (flash_kda.replay64).

The chain of ranks is simulated in this process: every rank has its own state object and its own tokens, and a hop is a
byte copy of the relay buffer (tests/replay_cp_dist.py runs the same over NCCL with torchrun). References: ONE
flash_kda.fwd / replay64.fwd64 call over each whole sequence (outputs), single-GPU prefill (state), single-GPU decode
after it (decode outputs).

  1. one sequence, random cuts       2. varlen batches: slots, earlier context, initial states, host / device plan
  3. zigzag (two passes)             4. decode after CP; final states moved to another rank
  5. ranks without tokens            6. head counts, a long sequence on 8 ranks, fp32 initial state
  7. relay buffer                    8. negative controls               9. without torch.distributed
"""
import os
import random
import sys

import pytest
import torch

from flash_kda import replay_cp as CP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp_helpers as T  # noqa: E402

dev = "cuda"
BYTES_PER_HEAD = {"c16": 45_092, "c64": 82_052}


def _reference(m, p, x, init=None, prefix=None):
    """(rows of x in ONE spec call over prefix + x, single-GPU 1-slot state after prefix + x)."""
    H = x["q"].shape[1]
    full = x if prefix is None else T.cat_tokens([prefix, x])
    Tf, Tx = full["q"].shape[0], x["q"].shape[0]
    ref_out = m.spec(full, p, init)[0][Tf - Tx:] if Tf else torch.empty(0, H, T.D, dtype=torch.bfloat16, device=dev)
    st = m.alloc(1, H, initial_state=init)
    if prefix is not None:
        m.prefill1(prefix, p, st)
    m.prefill1(x, p, st)
    return ref_out, st


def _check_decode(m, p, st, slots, ref_states, H, steps, seed, what):
    """``steps`` decode steps of every sequence, from the CP state (slots ``slots``, one batched call per step) and from
    the per-sequence single-GPU states (slot 0 each): bit-identical outputs."""
    N = len(slots)
    for s in range(steps):
        tok = T.make_tokens(N, H, seed=10_000 * seed + s)
        got = m.decode(tok, p, st, slots)
        for n in range(N):
            ref = m.decode(T.slice_tokens(tok, n, n + 1), p, ref_states[n], [0])
            T.assert_bitwise(got[n:n + 1], ref, f"{what}: step {s}, sequence {n}")


# ---------------------------------------------------------------------------------------------------------------------
# 1. one sequence, random cuts
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mod", T.MODS)
@pytest.mark.parametrize("P", [2, 3, 5, 8])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_one_sequence_random_cuts(mod, P, seed):
    """One sequence over P ranks cut at random offsets (aligned, unaligned, chunk +- 1, empty spans): outputs == ONE spec
    call, final state == single-GPU prefill, decode after it == decode after single-GPU prefill."""
    m = T.Mod(mod)
    C, H = m.C, 4
    rng = random.Random(100 * P + seed)
    L = rng.randint(3 * C, 12 * C) + rng.randint(0, C - 1)
    p = T.make_params(H, regime="slow_decay" if seed != 2 else "default", seed=seed)
    x = T.make_tokens(L, H, seed=seed)
    init = T.rand_state(1, H, seed) if seed % 2 else None
    spans = [T.random_spans(L, P, C, rng)]
    states = [m.alloc(1, H, initial_state=init if r == 0 else None) for r in range(P)]
    outs, cus, chain = T.run_chain_local(m, p, [x], spans, states, [None] * P)
    assert chain.hops == P - 1 and chain.bytes == (P - 1) * BYTES_PER_HEAD[mod] * H
    ref_out, ref_st = _reference(m, p, x, init)
    T.assert_bitwise(T.gather_outputs(outs, cus, 0), ref_out, f"outputs, spans {spans[0]}")
    T.assert_slot_equivalent(states[-1], 0, ref_st, 0, f"final state, spans {spans[0]}")
    _check_decode(m, p, states[-1], [0], [ref_st], H, steps=C + 3, seed=seed, what=f"decode, spans {spans[0]}")


# ---------------------------------------------------------------------------------------------------------------------
# 2. varlen batches
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mod", T.MODS)
@pytest.mark.parametrize("host_plan", [False, True])
def test_varlen_batch_slots_context(mod, host_plan):
    """Six sequences in one call (lengths 0, 1, C-1, C+1, 7C+5, 13C), each cut at its own random offsets over 4 ranks,
    different slots on every rank (pool of 9), earlier context on rank 0 for some (prefix lengths 0, 3, C, 0, C+2, 1),
    initial states for some; host plan (context_lens_cpu per rank) or device plan."""
    m = T.Mod(mod)
    C, H, P, pool = m.C, 4, 4, 9
    rng = random.Random(7 + host_plan)
    lens = [0, 1, C - 1, C + 1, 7 * C + 5, 13 * C]
    pre = [0, 3, C, 0, C + 2, 1]
    N = len(lens)
    p = T.make_params(H, seed=3)
    seqs = [T.make_tokens(L, H, seed=50 + n) for n, L in enumerate(lens)]
    prefixes = [T.make_tokens(c, H, seed=90 + n) for n, c in enumerate(pre)]
    inits = [T.rand_state(1, H, 20 + n) if n % 2 else None for n in range(N)]
    spans = [T.random_spans(L, P, C, rng) for L in lens]
    slots = [rng.sample(range(pool), N) for _ in range(P)]
    init_pool = torch.zeros(pool, H, T.D, T.D, device=dev)
    for n in range(N):
        if inits[n] is not None:
            init_pool[slots[0][n]] = inits[n][0]
    states = [m.alloc(pool, H, initial_state=init_pool if r == 0 else None) for r in range(P)]
    for n in range(N):      # earlier context: single-GPU prefill on rank 0 before the CP call
        m.prefill1(prefixes[n], p, states[0], slot=slots[0][n])
    outs, cus, _ = T.run_chain_local(m, p, seqs, spans, states, slots, ctx0=pre if host_plan else None)
    refs = [_reference(m, p, seqs[n], inits[n], prefixes[n]) for n in range(N)]
    for n in range(N):
        T.assert_bitwise(T.gather_outputs(outs, cus, n), refs[n][0], f"sequence {n} outputs, spans {spans[n]}")
        T.assert_slot_equivalent(states[-1], slots[-1][n], refs[n][1], 0, f"sequence {n} final state")
    _check_decode(m, p, states[-1], slots[-1], [r[1] for r in refs], H, steps=C + 3, seed=5, what="decode")


# ---------------------------------------------------------------------------------------------------------------------
# 3. zigzag
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mod", T.MODS)
def test_zigzag_two_passes(mod):
    """DualChunkSwap layout: rank r owns pieces r and 2P-1-r of every sequence. Pass 1 = chain 0..P-1 over the first
    halves, pass 2 = chain P-1..0 over the second halves (the states stay on rank P-1 in between); random (unaligned,
    possibly empty) piece boundaries. The final states end on rank 0."""
    m = T.Mod(mod)
    C, H, P = m.C, 4, 4
    rng = random.Random(11)
    lens = [9 * C + 7, 5 * C + 1]
    N = len(lens)
    p = T.make_params(H, seed=4)
    seqs = [T.make_tokens(L, H, seed=60 + n) for n, L in enumerate(lens)]
    pieces = [T.random_spans(L, 2 * P, C, rng) for L in lens]
    slots = [rng.sample(range(4), N) for _ in range(P)]
    states = [m.alloc(4, H) for _ in range(P)]
    first = [pc[:P] for pc in pieces]
    second = [pc[P:] for pc in pieces]
    outs1, cus1, _ = T.run_chain_local(m, p, seqs, first, states, slots)
    rest = [T.slice_tokens(x, sum(f), x["q"].shape[0]) for x, f in zip(seqs, first)]
    outs2, cus2, _ = T.run_chain_local(m, p, rest, second, states, slots, order=list(range(P - 1, -1, -1)))
    for n in range(N):
        got = torch.cat([T.gather_outputs(outs1, cus1, n), T.gather_outputs(outs2, cus2, n)])
        ref_out, ref_st = _reference(m, p, seqs[n])
        T.assert_bitwise(got, ref_out, f"sequence {n} outputs, pieces {pieces[n]}")
        T.assert_slot_equivalent(states[0], slots[0][n], ref_st, 0, f"sequence {n} final state on rank 0")


# ---------------------------------------------------------------------------------------------------------------------
# 4. decode after CP
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mod", T.MODS)
def test_decode_after_cp_matches_one_spec_call(mod):
    """A prompt over 3 ranks (unaligned cuts), then 2C+5 decode steps on the last rank: every decode output is the row of
    ONE spec call over prompt + answer."""
    m = T.Mod(mod)
    C, H, P = m.C, 4, 3
    L = 5 * C + 9
    p = T.make_params(H, seed=6)
    x = T.make_tokens(L, H, seed=70)
    steps = 2 * C + 5
    ans = T.make_tokens(steps, H, seed=71)
    spans = [[2 * C + 3, C + 1, L - 3 * C - 4]]
    states = [m.alloc(1, H) for _ in range(P)]
    T.run_chain_local(m, p, [x], spans, states, [None] * P)
    got = torch.cat([m.decode(T.slice_tokens(ans, s, s + 1), p, states[-1], [0]) for s in range(steps)])
    full = m.spec(T.cat_tokens([x, ans]), p)[0]
    T.assert_bitwise(got, full[L:], "decode outputs vs one spec call over prompt + answer")


@pytest.mark.parametrize("mod", T.MODS)
def test_final_states_moved_to_another_rank(mod):
    """pack_state on the last rank, unpack_state into other slots of another rank's pool (what send_state / recv_state
    do over NCCL): decoding there gives the same bits as decoding on the last rank."""
    m = T.Mod(mod)
    C, H, P = m.C, 4, 3
    rng = random.Random(12)
    lens = [4 * C + 3, 2 * C + 10]
    p = T.make_params(H, seed=7)
    seqs = [T.make_tokens(L, H, seed=80 + n) for n, L in enumerate(lens)]
    spans = [T.random_spans(L, P, C, rng) for L in lens]
    slots = [[0, 1], [2, 0], [1, 2]]
    states = [m.alloc(3, H) for _ in range(P)]
    T.run_chain_local(m, p, seqs, spans, states, slots)
    buf = CP.pack_state(states[-1], slot_ids=slots[-1])
    other = m.alloc(6, H)
    CP.unpack_state(other, buf, slot_ids=[4, 1])
    for s in range(C + 2):
        tok = T.make_tokens(2, H, seed=300 + s)
        T.assert_bitwise(m.decode(tok, p, other, [4, 1]), m.decode(tok, p, states[-1], slots[-1]), f"decode step {s}")


# ---------------------------------------------------------------------------------------------------------------------
# 5. ranks without tokens
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mod", T.MODS)
def test_ranks_without_tokens(mod):
    """Ranks 0, 2 and 4 (the last) own no token of any sequence: the first one passes its (initial) states on, the others
    pass on what they receive, and the last one ends with the final states although it computed nothing."""
    m = T.Mod(mod)
    C, H = m.C, 4
    lens = [3 * C + 5, C + 2]
    p = T.make_params(H, seed=8)
    seqs = [T.make_tokens(L, H, seed=85 + n) for n, L in enumerate(lens)]
    init = T.rand_state(2, H, 30)
    spans = [[0, C + 1, 0, 2 * C + 4, 0], [0, C + 2, 0, 0, 0]]
    states = [m.alloc(2, H, initial_state=init if r == 0 else None) for r in range(5)]
    outs, cus, chain = T.run_chain_local(m, p, seqs, spans, states, [None] * 5)
    assert chain.hops == 4
    for n in range(2):
        ref_out, ref_st = _reference(m, p, seqs[n], init[n:n + 1])
        T.assert_bitwise(T.gather_outputs(outs, cus, n), ref_out, f"sequence {n} outputs")
        T.assert_slot_equivalent(states[-1], n, ref_st, 0, f"sequence {n} final state")


# ---------------------------------------------------------------------------------------------------------------------
# 6. head counts, a long sequence, fp32 initial state
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mod", T.MODS)
@pytest.mark.parametrize("H", [1, 12, 96])
def test_head_counts(mod, H):
    m = T.Mod(mod)
    C = m.C
    rng = random.Random(H)
    L = 4 * C + 13
    p = T.make_params(H, seed=9)
    x = T.make_tokens(L, H, seed=90)
    spans = [T.random_spans(L, 3, C, rng)]
    states = [m.alloc(1, H) for _ in range(3)]
    outs, cus, _ = T.run_chain_local(m, p, [x], spans, states, [None] * 3)
    ref_out, ref_st = _reference(m, p, x)
    T.assert_bitwise(T.gather_outputs(outs, cus, 0), ref_out, f"H={H} outputs, spans {spans[0]}")
    T.assert_slot_equivalent(states[-1], 0, ref_st, 0, f"H={H} final state")


@pytest.mark.parametrize("mod", T.MODS)
def test_long_sequence_eight_ranks(mod):
    """300 chunks + 17 tokens over 8 ranks, even spans shifted by up to a chunk (unaligned): many fwd chunks per rank."""
    m = T.Mod(mod)
    C, H, P = m.C, 4, 8
    rng = random.Random(13)
    L = 300 * C + 17
    p = T.make_params(H, seed=10)
    x = T.make_tokens(L, H, seed=91)
    ev = T.even_spans(L, P)
    cuts = [sum(ev[:i]) + rng.randint(-C + 1, C - 1) for i in range(1, P)]
    b = [0] + cuts + [L]
    spans = [[b[i + 1] - b[i] for i in range(P)]]
    states = [m.alloc(1, H) for _ in range(P)]
    outs, cus, _ = T.run_chain_local(m, p, [x], spans, states, [None] * P)
    ref_out, ref_st = _reference(m, p, x)
    T.assert_bitwise(T.gather_outputs(outs, cus, 0), ref_out, f"outputs, spans {spans[0]}")
    T.assert_slot_equivalent(states[-1], 0, ref_st, 0, "final state")


@pytest.mark.parametrize("mod", T.MODS)
def test_fp32_initial_state(mod):
    """Rank 0 seeded with an fp32 initial state (rounded to bf16 once, as the kernels do on entry)."""
    m = T.Mod(mod)
    C, H, P = m.C, 4, 3
    L = 6 * C + 5
    p = T.make_params(H, seed=11)
    x = T.make_tokens(L, H, seed=92)
    init = T.rand_state(1, H, 40)
    assert init.dtype == torch.float32
    states = [m.alloc(1, H, initial_state=init if r == 0 else None) for r in range(P)]
    outs, cus, _ = T.run_chain_local(m, p, [x], [[C + 7, 3 * C, L - 4 * C - 7]], states, [None] * P)
    ref_out, ref_st = _reference(m, p, x, init)
    T.assert_bitwise(T.gather_outputs(outs, cus, 0), ref_out, "outputs")
    T.assert_slot_equivalent(states[-1], 0, ref_st, 0, "final state")


# ---------------------------------------------------------------------------------------------------------------------
# 7. relay buffer
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mod", T.MODS)
def test_relay_buffer_roundtrip(mod):
    """pack_state / unpack_state copy every byte of the chosen slots (stale rows included) into other slots and leave the
    rest alone; the buffer holds 45,092 (chunk 16) / 82,052 (chunk 64) bytes per sequence and head."""
    m = T.Mod(mod)
    H = 3
    src, dst = m.alloc(5, H), m.alloc(7, H)
    gen = torch.Generator(device=dev).manual_seed(5)
    for t in src._tensors():
        w = t.view(torch.int16) if t.element_size() == 2 else t
        w.copy_(torch.randint(-30000, 30000, w.shape, generator=gen, device=dev, dtype=w.dtype))
    before = [t.clone() for t in dst._tensors()]
    buf = CP.pack_state(src, slot_ids=[3, 0])
    assert buf.dtype == torch.uint8 and buf.numel() == CP.state_nbytes(src, 2) == 2 * H * BYTES_PER_HEAD[mod]
    CP.unpack_state(dst, buf, slot_ids=torch.tensor([6, 2], device=dev))
    for a, b, old in zip(src._tensors(), dst._tensors(), before):
        assert torch.equal(T.bits(a[3]), T.bits(b[6])) and torch.equal(T.bits(a[0]), T.bits(b[2]))
        for s in (0, 1, 3, 4, 5):
            assert torch.equal(T.bits(b[s]), T.bits(old[s]))
    with pytest.raises(ValueError):
        CP.unpack_state(dst, buf[:-4], slot_ids=[6, 2])
    with pytest.raises(ValueError):
        CP.pack_state(src, n=6)


# ---------------------------------------------------------------------------------------------------------------------
# 8. negative controls
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mod", T.MODS)
def test_negative_controls(mod):
    """The tests see a wrong relay: (a) dropping the open chunk's rows in flight breaks the bits after an unaligned cut
    and changes nothing after an aligned one (the open chunk is empty there), which is why the whole state travels;
    (b) a 1-ulp change of S in flight breaks the bits."""
    m = T.Mod(mod)
    C, H = m.C, 4
    L = 6 * C
    p = T.make_params(H, seed=12)
    x = T.make_tokens(L, H, seed=93)
    ref_out, _ = _reference(m, p, x)
    probe = m.alloc(1, H)

    def drop_rows(buf):
        for v in CP._views(probe, buf, 1)[1:5]:
            v.zero_()

    def bump_s(buf):
        CP._views(probe, buf, 1)[0].view(torch.int16).add_(1)

    def run(cut, corrupt):
        states = [m.alloc(1, H) for _ in range(2)]
        outs, cus, _ = T.run_chain_local(m, p, [x], [[cut, L - cut]], states, [None] * 2,
                                         chain=T.LocalChain(2, corrupt=corrupt))
        return T.gather_outputs(outs, cus, 0)

    assert T.n_diff(run(2 * C + 5, drop_rows), ref_out) > 0, "rows dropped at an unaligned cut went unnoticed"
    T.assert_bitwise(run(2 * C, drop_rows), ref_out, "rows dropped at an aligned cut")
    assert T.n_diff(run(2 * C, bump_s), ref_out) > 0, "a changed S went unnoticed"
    T.assert_bitwise(run(2 * C + 5, None), ref_out, "the uncorrupted relay")


# ---------------------------------------------------------------------------------------------------------------------
# 9. without torch.distributed
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mod", T.MODS)
def test_without_torch_distributed(mod):
    """No process group, no chain: replay_cp.prefill is the module's plain prefill (a world of one); a chain needs a
    process group."""
    import torch.distributed as dist
    assert not (dist.is_available() and dist.is_initialized())
    m = T.Mod(mod)
    C, H = m.C, 4
    x = T.make_tokens(3 * C + 2, H, seed=94)
    p = T.make_params(H, seed=13)
    st = m.alloc(1, H)
    got = T.cp_call(m, p, x, [0, x["q"].shape[0]], st, None)
    ref_out, ref_st = _reference(m, p, x)
    T.assert_bitwise(got, ref_out, "outputs")
    T.assert_slot_equivalent(st, 0, ref_st, 0, "state")
    with pytest.raises(RuntimeError):
        T.cp_call(m, p, x, [0, x["q"].shape[0]], m.alloc(1, H), None, chain=[0, 1])
    with pytest.raises(TypeError):
        CP.prefill(x["q"][None], x["k"][None], x["v"][None], x["g"][None], x["beta"][None], p["scale"],
                   torch.empty_like(x["q"][None]), p["A_log"], p["dt_bias"], p["lower_bound"], object())
