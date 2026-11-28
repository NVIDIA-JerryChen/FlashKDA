"""Shared helpers of the CP tests: tests/test_replay_cp.py (chain of ranks simulated in one process) and
tests/replay_cp_dist.py (torchrun, NCCL).

Every comparison is on raw bits (int16 views of bf16, int32 views of int32 / fp32), so -0 / +0 and NaN payloads count as
differences. Output buffers start as NaN, so no comparison can pass on untouched buffers.
"""
import math

import torch

import flash_kda
from flash_kda import replay, replay64
from flash_kda import replay_cp as CP

D = 128
TOK = ("q", "k", "v", "g", "beta")
NAN = float("nan")
ROW_FIELDS = ("rows_k", "rows_v", "rows_g", "rows_beta")


# ---------------------------------------------------------------------------------------------------------------------
# the two modules
# ---------------------------------------------------------------------------------------------------------------------
class Mod:
    """c16 = flash_kda.replay (specification: ONE flash_kda.fwd call), c64 = flash_kda.replay64 (specification: ONE
    replay64.fwd64 call)."""

    def __init__(self, name):
        assert name in ("c16", "c64"), name
        self.name = name
        self.R = replay if name == "c16" else replay64
        self.C = self.R.CHUNK

    def __repr__(self):
        return self.name

    def spec(self, x, p, initial_state=None):
        """ONE specification call over one packed sequence ``x`` ([T, H, D] tokens, T > 0), from ``initial_state``
        ([1, H, D, D], rounded to bf16 as both kernels do on entry). Returns (out [T, H, D], final bf16 [1, H, D, D])."""
        T, H = x["q"].shape[0], x["q"].shape[1]
        dev = x["q"].device
        out = torch.full((1, T, H, D), NAN, dtype=torch.bfloat16, device=dev)
        fin = torch.full((1, H, D, D), NAN, dtype=torch.bfloat16, device=dev)
        init = None if initial_state is None else initial_state.to(torch.bfloat16).contiguous()
        args = (x["q"][None], x["k"][None], x["v"][None], x["g"][None], x["beta"][None], p["scale"], out, p["A_log"],
                p["dt_bias"], p["lower_bound"])
        if self.name == "c16":
            flash_kda.fwd(*args, initial_state=init, final_state=fin)
        else:
            replay64.fwd64(*args, initial_state=init, final_state=fin)
        assert bool(torch.isfinite(out.float()).all()), "specification outputs are not all finite"
        return out[0], fin

    def alloc(self, P, H, initial_state=None, device="cuda"):
        return self.R.alloc_state(P, H, device=device, initial_state=initial_state)

    def prefill1(self, x, p, st, slot=0):
        """Single-GPU prefill of one packed sequence into slot ``slot``. Returns out [T, H, D]."""
        T, H = x["q"].shape[0], x["q"].shape[1]
        dev = x["q"].device
        out = torch.full((1, T, H, D), NAN, dtype=torch.bfloat16, device=dev)
        if T:
            self.R.prefill(x["q"][None], x["k"][None], x["v"][None], x["g"][None], x["beta"][None], p["scale"], out,
                           p["A_log"], p["dt_bias"], p["lower_bound"], st,
                           slot_ids=torch.tensor([slot], dtype=torch.int32, device=dev))
        return out[0]

    def decode(self, tok, p, st, slots):
        """One decode step of N sequences: ``tok`` packed [N, H, D] (beta [N, H]), sequence n in slot ``slots[n]``."""
        out = torch.full_like(tok["q"], NAN)
        sl = torch.tensor(slots, dtype=torch.int32, device=tok["q"].device)
        self.R.decode(tok["q"], tok["k"], tok["v"], tok["g"], tok["beta"], p["scale"], out, p["A_log"], p["dt_bias"],
                      p["lower_bound"], st, slot_ids=sl)
        return out


MODS = ("c16", "c64")


# ---------------------------------------------------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------------------------------------------------
def make_params(H, regime="slow_decay", seed=0, device="cuda"):
    """``slow_decay`` (long memory, the default here): the relayed state reaches every later token. ``default``: the
    gates of tests/test_replay.py."""
    gen = torch.Generator(device=device).manual_seed(10_000 + seed)
    A_log = torch.rand(H, generator=gen, device=device, dtype=torch.float32)
    dt_bias = torch.rand(H, D, generator=gen, device=device, dtype=torch.float32)
    if regime == "slow_decay":
        dt_bias = dt_bias - 8.0
    else:
        assert regime == "default", regime
    return dict(scale=1.0 / math.sqrt(D), A_log=A_log, dt_bias=dt_bias, lower_bound=-5.0)


def make_tokens(T, H, seed=0, device="cuda"):
    """Raw per-token inputs, packed [T, H, D] (beta [T, H]); the kernels apply l2norm / gate / sigmoid themselves."""
    gen = torch.Generator(device=device).manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=gen, device=device, dtype=torch.float32)  # noqa: E731
    q, k, v, g, beta = rnd(T, H, D), rnd(T, H, D), rnd(T, H, D), rnd(T, H, D), rnd(T, H)
    bf = lambda t: t.to(torch.bfloat16).contiguous()  # noqa: E731
    return dict(q=bf(q), k=bf(k), v=bf(v), g=bf(g), beta=bf(beta))


def rand_state(N, H, seed, device="cuda", scale=0.05):
    gen = torch.Generator(device=device).manual_seed(777 + seed)
    return torch.randn(N, H, D, D, generator=gen, device=device) * scale


def slice_tokens(x, a, b):
    return {n: t[a:b].contiguous() for n, t in x.items()}


def cat_tokens(parts):
    return {n: torch.cat([p[n] for p in parts], dim=0).contiguous() for n in TOK}


def stack_tokens(parts):
    return {n: torch.stack([p[n] for p in parts]).contiguous() for n in TOK}


def random_spans(L, P, C, rng):
    """P contiguous spans (lengths summing to L) of a length-L sequence. The cuts mix arbitrary offsets, chunk multiples,
    chunk multiples +- 1, repeated cuts (empty spans) and the two ends (empty first / last spans)."""
    cuts = []
    for _ in range(P - 1):
        r = rng.random()
        if r < 0.35:
            c = rng.randint(0, L)
        elif r < 0.55:
            c = C * rng.randint(0, L // C)
        elif r < 0.75:
            c = C * rng.randint(0, L // C) + rng.choice((-1, 1))
        elif r < 0.9 and cuts:
            c = rng.choice(cuts)
        else:
            c = rng.choice((0, L))
        cuts.append(min(max(c, 0), L))
    b = [0] + sorted(cuts) + [L]
    return [b[i + 1] - b[i] for i in range(P)]


def even_spans(L, P):
    return [L * (i + 1) // P - L * i // P for i in range(P)]


def rank_inputs(seqs, spans, j):
    """Chain position j's part of every sequence: (packed tokens, cu_seqlens host list, span offsets).
    ``spans[n][j]`` is the length of sequence n's span at chain position j."""
    parts, cu, offs = [], [0], []
    for x, sp in zip(seqs, spans):
        a = sum(sp[:j])
        parts.append(slice_tokens(x, a, a + sp[j]))
        cu.append(cu[-1] + sp[j])
        offs.append(a)
    return cat_tokens(parts), cu, offs


# ---------------------------------------------------------------------------------------------------------------------
# bits
# ---------------------------------------------------------------------------------------------------------------------
def bits(t):
    t = t.contiguous()
    return t.view(torch.int16) if t.dtype in (torch.bfloat16, torch.float16) else t.view(torch.int32)


def n_diff(a, b):
    return int((bits(a) != bits(b)).sum())


def assert_bitwise(a, b, what):
    assert a.shape == b.shape, f"{what}: shape {tuple(a.shape)} vs {tuple(b.shape)}"
    assert a.dtype == b.dtype, f"{what}: dtype {a.dtype} vs {b.dtype}"
    diff = bits(a) != bits(b)
    n = int(diff.sum())
    if n:
        first = tuple(int(i) for i in diff.nonzero()[0])
        raise AssertionError(f"{what}: {n} of {diff.numel()} elements differ; first at {first}: "
                             f"{a[first[:-1]].flatten()[first[-1]].item()} vs {b[first[:-1]].flatten()[first[-1]].item()}")


def assert_slot_equivalent(a, sa, b, sb, what):
    """Slot ``sa`` of state ``a`` and slot ``sb`` of state ``b`` are the same continuation point: S, pos (every head)
    and the open chunk's meaningful rows (< pos); stale rows beyond pos may differ."""
    pa, pb = a.pos[sa], b.pos[sb]
    assert torch.equal(pa, pb), f"{what}: pos {pa.tolist()} vs {pb.tolist()}"
    assert_bitwise(a.S[sa], b.S[sb], f"{what}: S")
    r = int(pa[0])
    for name in ROW_FIELDS:
        assert_bitwise(getattr(a, name)[sa, :, :r], getattr(b, name)[sb, :, :r], f"{what}: {name}[:{r}]")


# ---------------------------------------------------------------------------------------------------------------------
# one rank's CP call, and the chain simulated in one process
# ---------------------------------------------------------------------------------------------------------------------
def cp_call(mod, p, xl, cu_h, st, slots, *, ctx=None, **kw):
    """``replay_cp.prefill`` on one rank's packed tokens ``xl`` with cu_seqlens ``cu_h`` (host list). ``slots``: this
    rank's slot per sequence (None = 0..N-1); ``ctx``: host plan (context_lens_cpu). Returns out [T, H, D]."""
    T, H = xl["q"].shape[0], xl["q"].shape[1]
    dev = xl["q"].device
    out = torch.full((1, T, H, D), NAN, dtype=torch.bfloat16, device=dev)
    cu = torch.tensor(cu_h, dtype=torch.int64, device=dev)
    sl = None if slots is None else torch.tensor(slots, dtype=torch.int32, device=dev)
    CP.prefill(xl["q"][None], xl["k"][None], xl["v"][None], xl["g"][None], xl["beta"][None], p["scale"], out,
               p["A_log"], p["dt_bias"], p["lower_bound"], st, cu_seqlens=cu, slot_ids=sl,
               context_lens_cpu=ctx, cu_seqlens_cpu=None if ctx is None else cu_h, **kw)
    return out[0]


class LocalChain:
    """In-process stand-in for the chain over torch.distributed: chain positions 0..P-1 run one after another, and a
    hop is a byte copy of the relay buffer (what NCCL send / recv does). ``corrupt(buf)`` edits a buffer in flight
    (negative controls)."""

    def __init__(self, P, corrupt=None):
        self.P, self.box, self.corrupt = P, {}, corrupt
        self.hops, self.bytes = 0, 0

    def link(self, j):
        return _LocalLink(self, j)


class _LocalLink:
    def __init__(self, chain, j):
        self.chain, self.j = chain, j

    @property
    def first(self):
        return self.j == 0

    @property
    def last(self):
        return self.j == self.chain.P - 1

    def recv(self, buf):
        buf.copy_(self.chain.box.pop(self.j))

    def send(self, buf):
        sent = buf.clone()
        if self.chain.corrupt is not None:
            self.chain.corrupt(sent)
        self.chain.box[self.j + 1] = sent
        self.chain.hops += 1
        self.chain.bytes += sent.numel()


def run_chain_local(mod, p, seqs, spans, states, slots, *, order=None, ctx0=None, chain=None):
    """One CP call over the chain simulated in this process. ``order[j]`` = rank at chain position j (default j);
    ``states[r]`` / ``slots[r]``: rank r's state and per-sequence slots; ``spans[n][j]``: span of sequence n at chain
    position j; ``ctx0`` (host plan): tokens each sequence holds before the call. Returns (outs, cus, chain) per chain
    position."""
    P = len(spans[0])
    order = list(range(P)) if order is None else order
    chain = LocalChain(P) if chain is None else chain
    outs, cus = [], []
    for j, r in enumerate(order):
        xl, cu_h, offs = rank_inputs(seqs, spans, j)
        ctx = None if ctx0 is None else [c + o for c, o in zip(ctx0, offs)]
        outs.append(cp_call(mod, p, xl, cu_h, states[r], slots[r], ctx=ctx, _link=chain.link(j)))
        cus.append(cu_h)
    return outs, cus, chain


def gather_outputs(outs, cus, n):
    """Sequence n's outputs of a chain run, in sequence order."""
    return torch.cat([o[cu[n]:cu[n + 1]] for o, cu in zip(outs, cus)], dim=0)
