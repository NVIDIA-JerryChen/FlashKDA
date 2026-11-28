"""Context parallelism (CP) for ``flash_kda.replay`` (chunk 16) and ``flash_kda.replay64`` (chunk 64): exact state relay.

Each sequence of a call is cut into contiguous token spans, one per rank of a *chain* (an order of the ranks of a process
group; the spans of a sequence follow the chain in sequence order). Chain rank i receives the replay state of every
sequence of the call from chain rank i-1, appends its own spans with the module's unmodified ``prefill`` and sends the
states on to chain rank i+1. The last chain rank ends with the states that ``decode`` continues from.

What travels is the WHOLE replay state of a sequence (``S`` at the last chunk boundary, the raw k / v / g / beta rows of
the open chunk, ``pos``), as raw bytes. A hop is therefore indistinguishable from the state staying on one GPU between
two chunked-prefill calls, which the modules already reproduce bit for bit at any cut. Hence:

* spans may start and end anywhere (no chunk alignment), may be empty, and may differ from sequence to sequence;
* every output and every final state are the bits of single-GPU ``prefill`` over the whole sequence, i.e. of ONE
  ``flash_kda.fwd`` (chunk 16) / ``replay64.fwd64`` (chunk 64) call over it, for any number of ranks, any chain order
  and any cuts; ``decode`` after a CP prefill is ``decode`` after a single-GPU prefill.

No kernel is added or changed: each rank runs the existing prefill path on its own tokens.

Cost: the chain is serial (chain rank i starts once chain rank i-1 has finished its part of the call), so CP does not
shorten the KDA work of one sequence; it spreads tokens and activations over GPUs. A hop moves ``state_nbytes(state, N)``
bytes: 45,092 B per sequence and head for chunk 16, 82,052 B for chunk 64.
"""
from typing import Optional

import torch

__all__ = ["state_nbytes", "pack_state", "unpack_state", "send_state", "recv_state", "prefill"]


# ---------------------------------------------------------------------------------------------------------------------
# state <-> relay buffer
# ---------------------------------------------------------------------------------------------------------------------
def _module(state):
    from . import replay, replay64
    if isinstance(state, replay.ReplayState):
        return replay
    if isinstance(state, replay64.ReplayState64):
        return replay64
    raise TypeError("flash_kda.replay_cp: state must be a replay.ReplayState or a replay64.ReplayState64, "
                    f"got {type(state).__name__}")


def _count(state, slot_ids, n):
    if n is not None:
        return int(n)
    if slot_ids is not None:
        return len(slot_ids)
    return state.P


def _slot_index(state, slot_ids, n):
    """int64 device index of the slots of the ``n`` sequences (``slot_ids``, default 0..n-1)."""
    dev = state.S.device
    if slot_ids is None:
        if n > state.P:
            raise ValueError(f"flash_kda.replay_cp: {n} sequences but the state has {state.P} slots (pass slot_ids)")
        return torch.arange(n, device=dev, dtype=torch.int64)
    if not torch.is_tensor(slot_ids):
        slot_ids = torch.tensor([int(s) for s in slot_ids], dtype=torch.int64)
    if slot_ids.dim() != 1 or slot_ids.numel() != n:
        raise ValueError(f"flash_kda.replay_cp: slot_ids must hold one slot per sequence ({n})")
    return slot_ids.to(device=dev, dtype=torch.int64)


def state_nbytes(state, n: int = 1) -> int:
    """Bytes of the relay buffer for ``n`` sequences (``pack_state``), i.e. one hop of a call with ``n`` sequences."""
    return int(n) * sum(t[0].numel() * t.element_size() for t in state._tensors())


def _views(state, buf, n):
    """Field-major views of a relay buffer: one contiguous ``[n, ...]`` view per state field (S, rows_k, rows_v, rows_g,
    rows_beta, pos), in ``state._tensors()`` order. Every field starts at a multiple of its element size."""
    views, off = [], 0
    for t in state._tensors():
        nb = n * t[0].numel() * t.element_size()
        views.append(buf[off:off + nb].view(t.dtype).view(n, *t.shape[1:]))
        off += nb
    return views


def _check_buf(state, buf, n):
    if buf.dtype != torch.uint8 or buf.dim() != 1 or buf.numel() != state_nbytes(state, n):
        raise ValueError(f"flash_kda.replay_cp: relay buffer must be uint8 [{state_nbytes(state, n)}] for {n} sequences "
                         f"of this state, got {buf.dtype} {tuple(buf.shape)}")
    if buf.device != state.S.device:
        raise ValueError(f"flash_kda.replay_cp: relay buffer on {buf.device}, state on {state.S.device}")


def _pack(state, idx, n):
    buf = torch.empty(state_nbytes(state, n), dtype=torch.uint8, device=state.S.device)
    for t, view in zip(state._tensors(), _views(state, buf, n)):
        torch.index_select(t, 0, idx, out=view)
    return buf


def _unpack(state, buf, idx, n):
    _check_buf(state, buf, n)
    for t, view in zip(state._tensors(), _views(state, buf, n)):
        t.index_copy_(0, idx, view)


def pack_state(state, slot_ids=None, n: Optional[int] = None) -> torch.Tensor:
    """The complete state of ``n`` sequences as ONE flat uint8 device buffer (a byte copy; ``unpack_state`` restores the
    exact bits, stale rows included). Sequence ``j`` is slot ``slot_ids[j]`` (default ``j``); ``n`` defaults to
    ``len(slot_ids)``, else to every slot."""
    n = _count(state, slot_ids, n)
    return _pack(state, _slot_index(state, slot_ids, n), n)


def unpack_state(state, buf: torch.Tensor, slot_ids=None, n: Optional[int] = None):
    """Overwrite ``n`` slots of ``state`` (``slot_ids``, default 0..n-1) with a ``pack_state`` buffer. The slots may
    differ from the sender's; only the sequence order of the buffer matters."""
    n = _count(state, slot_ids, n)
    _unpack(state, buf, _slot_index(state, slot_ids, n), n)


# ---------------------------------------------------------------------------------------------------------------------
# transport (torch.distributed point-to-point; a byte copy over NCCL)
# ---------------------------------------------------------------------------------------------------------------------
def _dist():
    import torch.distributed as dist
    return dist


def _global_rank(group, r):
    return r if group is None else _dist().get_global_rank(group, r)


def _no_capture(what):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"flash_kda.replay_cp.{what}: the relay must run outside CUDA graph capture")


def send_state(state, dst: int, slot_ids=None, n: Optional[int] = None, group=None):
    """Send the state of ``n`` sequences to rank ``dst`` of ``group`` (e.g. to decode them on another GPU)."""
    _no_capture("send_state")
    _dist().send(pack_state(state, slot_ids, n), dst=_global_rank(group, dst), group=group)


def recv_state(state, src: int, slot_ids=None, n: Optional[int] = None, group=None):
    """Receive the state of ``n`` sequences from rank ``src`` of ``group`` into ``slot_ids`` (overwritten)."""
    _no_capture("recv_state")
    n = _count(state, slot_ids, n)
    buf = torch.empty(state_nbytes(state, n), dtype=torch.uint8, device=state.S.device)
    _dist().recv(buf, src=_global_rank(group, src), group=group)
    unpack_state(state, buf, slot_ids, n)


class _Link:
    """This process's place in the chain: ``recv`` from the previous chain rank, ``send`` to the next one."""

    def __init__(self, group=None, chain=None):
        self.group, self.prev, self.next = group, None, None
        dist = _dist()
        if not (dist.is_available() and dist.is_initialized()):
            if group is not None or (chain is not None and [int(r) for r in chain] != [0]):
                raise RuntimeError("flash_kda.replay_cp.prefill: torch.distributed is not initialised")
            return                                    # a world of one: plain prefill
        size, rank = dist.get_world_size(group), dist.get_rank(group)
        if rank < 0:
            raise RuntimeError("flash_kda.replay_cp.prefill: this process is not a member of the group")
        order = list(range(size)) if chain is None else [int(r) for r in chain]
        if sorted(order) != list(range(size)):
            raise ValueError(f"flash_kda.replay_cp.prefill: chain {order} must list every rank of the group "
                             f"(0..{size - 1}) exactly once")
        i = order.index(rank)
        self.prev = order[i - 1] if i > 0 else None
        self.next = order[i + 1] if i + 1 < size else None

    @property
    def first(self):
        return self.prev is None

    @property
    def last(self):
        return self.next is None

    def recv(self, buf):
        _dist().recv(buf, src=_global_rank(self.group, self.prev), group=self.group)

    def send(self, buf):
        _dist().send(buf, dst=_global_rank(self.group, self.next), group=self.group)


# ---------------------------------------------------------------------------------------------------------------------
def prefill(q, k, v, g, beta, scale, out, A_log, dt_bias, lower_bound, state, cu_seqlens=None, slot_ids=None, *,
            group=None, chain=None, context_lens_cpu=None, cu_seqlens_cpu=None, _link=None, **module_kwargs):
    """CP prefill: append THIS rank's span of every sequence of the call and relay the states along the chain.

    Arguments as ``flash_kda.replay.prefill`` / ``flash_kda.replay64.prefill`` (the module follows the type of
    ``state``), applied to this rank's tokens: sequence ``n`` of the input (batch entry ``n``, or ``cu_seqlens[n]:
    cu_seqlens[n+1]``) is the span of sequence ``n`` that this rank owns, of any length (0 included), and continues state
    slot ``slot_ids[n]`` (default ``n``; slots may differ from rank to rank).

    Contract (every rank of ``group`` calls it once per CP call):

    * the same ``N`` sequences in the same order, the same state type and head count on every rank;
    * ``chain`` (default ``0 .. size-1``): ranks of ``group`` in sequence order; the spans of every sequence follow it;
    * the first chain rank continues from its own slots (fresh or holding earlier context); on every other rank the slots
      are overwritten by the states it receives;
    * afterwards the last chain rank's slots hold the states ``decode`` continues from (``send_state`` / ``recv_state``
      move them); outputs stay on the rank that owns the span.

    ``context_lens_cpu`` (host plan, optional): tokens each sequence holds before THIS rank's span (tokens before the CP
    call plus the earlier spans of the chain). Several spans per rank (e.g. zigzag: chain 0..P-1 over the first halves,
    then P-1..0 over the second halves): one call per pass. Without torch.distributed (and without ``group`` /
    ``chain``) this is the module's plain ``prefill``. The relay uses the current stream and torch.distributed
    point-to-point (NCCL for CUDA tensors); it must run outside CUDA graph capture.
    """
    mod = _module(state)
    N = q.shape[0] if cu_seqlens is None else cu_seqlens.numel() - 1
    link = _link if _link is not None else _Link(group, chain)
    if not (link.first and link.last):
        _no_capture("prefill")
    idx = _slot_index(state, slot_ids, N)
    if not link.first:
        buf = torch.empty(state_nbytes(state, N), dtype=torch.uint8, device=state.S.device)
        link.recv(buf)
        _unpack(state, buf, idx, N)
    if q.shape[0] * q.shape[1] > 0:     # a rank without tokens only passes the states on (no kernel sees T = 0)
        mod.prefill(q, k, v, g, beta, scale, out, A_log, dt_bias, lower_bound, state, cu_seqlens, slot_ids,
                    context_lens_cpu=context_lens_cpu, cu_seqlens_cpu=cu_seqlens_cpu, **module_kwargs)
    if not link.last:
        link.send(_pack(state, idx, N))
