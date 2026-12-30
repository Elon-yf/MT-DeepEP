"""Use this batch's device metadata for pinned local BF16 EP2 Dispatch."""

import json
from collections import Counter
from contextvars import ContextVar
from functools import wraps
from itertools import accumulate


def expected_receive(peers, rank, slots):
    """Sum the two current send layouts, independent of receive counters."""
    if len(peers) != 2 or rank not in (0, 1) or slots not in (64, 80):
        raise ValueError("expected a local BF16 EP2 Dispatch")
    for source_rows, layout in peers:
        if (
            not 0 < source_rows <= 1024
            or len(layout) != 2 + 2 * slots
            or any(not 0 <= n <= source_rows for n in layout)
            or sum(layout[2:]) > 8 * source_rows
        ):
            raise ValueError("invalid current send layout")
    prefix = tuple(accumulate(layout[rank] for _, layout in peers))
    start = 2 + rank * slots
    counts = tuple(
        sum(layout[i] for _, layout in peers) for i in range(start, start + slots)
    )
    return prefix, counts


def qualify_received(prefix, keys, senders, peers, rank, slots):
    """Verify exact receive geometry before returning fresh FFN counts."""
    expected_prefix, expected_counts = expected_receive(peers, rank, slots)
    if tuple(prefix) != expected_prefix:
        raise RuntimeError(f"Dispatch prefix {prefix} differs from {expected_prefix}")
    if len(keys) != prefix[-1] or len(senders) != prefix[-1]:
        raise RuntimeError("Dispatch receive rows differ from the prefix")
    start = 0
    for (source_rows, _), end in zip(peers, expected_prefix, strict=True):
        segment = senders[start:end]
        if len(set(segment)) != len(segment) or any(
            not 0 <= i < source_rows for i in segment
        ):
            raise RuntimeError("Dispatch returned invalid or duplicate source rows")
        start = end
    if any(len(row) != 8 or not any(slot >= 0 for slot in row) for row in keys):
        raise RuntimeError("Dispatch returned a row with no local Top-8 route")
    seen = Counter(slot for row in keys for slot in row if slot != -1)
    if any(not 0 <= slot < slots for slot in seen):
        raise RuntimeError("Dispatch returned an invalid physical slot")
    actual = tuple(seen[i] for i in range(slots))
    if actual != expected_counts:
        raise RuntimeError(
            f"Dispatch rank {rank} received {sum(actual)} routes, expected "
            f"{sum(expected_counts)}; differing slots "
            f"{[i for i, (a, b) in enumerate(zip(actual, expected_counts)) if a != b]}"
        )
    return actual


def install():
    """Prepare the normal buffer hook for real FFN calls, excluding calibration."""
    from probeep_runtime.musa_prefill import HighThroughputExpertRuntime

    active = ContextVar("live29_ffn_dispatch", default=None)
    forward = HighThroughputExpertRuntime.forward

    @wraps(forward)
    def dispatch_for_ffn(runtime, *args, **kwargs):
        token = active.set(runtime.buffer)
        try:
            return forward(runtime, *args, **kwargs)
        finally:
            active.reset(token)

    HighThroughputExpertRuntime.forward = dispatch_for_ffn

    def attach(buf):
        _install_on_normal_buffer(buf, active.get)

    return attach


def _install_on_normal_buffer(buf, active_buffer):
    """Keep the wheel unchanged and wrap only the private normal buffer."""
    import torch
    import torch.distributed as dist
    from sglang.srt.distributed.parallel_state import get_tp_group

    if getattr(buf, "_live29_checked_dispatch", False):
        return
    if buf.low_latency_mode or buf.use_ace or buf.runtime.get_num_rdma_ranks() != 1:
        raise RuntimeError("checked Dispatch is only for the normal local IPC buffer")
    cpu_group = get_tp_group().cpu_group
    if dist.get_world_size(cpu_group) != 2 or dist.get_rank(cpu_group) != buf.rank:
        raise RuntimeError("Dispatch and TP control ranks disagree")
    native = buf.dispatch
    logged = set()

    @wraps(native)
    def dispatch(x, *args, **kwargs):
        if active_buffer() is not buf:
            return native(x, *args, **kwargs)
        ready = kwargs.get("previous_event")
        topk = kwargs.get("topk_idx")
        per_rank = kwargs.get("num_tokens_per_rank")
        per_expert = kwargs.get("num_tokens_per_expert")
        if (
            args
            or kwargs.get("handle") is not None
            or kwargs.get("num_worst_tokens", 0)
            or kwargs.get("expert_alignment") != 1
            or not kwargs.get("async_finish")
            or ready is None
            or not isinstance(x, torch.Tensor)
            or x.ndim != 2
            or x.shape[1] != 2048
            or x.dtype != torch.bfloat16
            or topk is None
            or topk.shape != (x.shape[0], 8)
            or per_rank is None
            or per_rank.shape != (2,)
            or per_expert is None
            or per_expert.shape not in ((128,), (160,))
        ):
            raise RuntimeError("unqualified live29 normal Dispatch call")
        slots = per_expert.numel() // 2
        ready.current_stream_wait()
        layout = torch.cat((per_rank, per_expert)).tolist()
        peers = [None, None]
        dist.all_gather_object(peers, (x.shape[0], layout), group=cpu_group)
        expected_receive(peers, buf.rank, slots)
        cap = sum(rows for rows, _ in peers)
        # The official local wheel skips its mapped host counters when given a
        # safe receive bound. Actual rows still follow its device prefix.
        kwargs["num_worst_tokens"] = cap
        received, keys, gates, counts, handle, done = native(x, **kwargs)
        if (
            counts
            or received.shape != (cap, 2048)
            or keys.shape != (cap, 8)
            or gates.shape != keys.shape
        ):
            raise RuntimeError("wheel did not return bounded local Dispatch")
        prefix_matrix, _, _, source_indices, _, _ = handle
        done.current_stream_wait()
        prefix = prefix_matrix[:, buf.rank].tolist()
        rows = prefix[-1]
        if not 0 <= rows <= cap or source_indices.shape != (cap,):
            raise RuntimeError("invalid bounded Dispatch receive capacity or prefix")
        counts = qualify_received(
            prefix,
            keys[:rows].tolist(),
            source_indices[:rows].tolist(),
            peers,
            buf.rank,
            slots,
        )
        # Keep the native routing handle; trim only its per-row source view
        # along with the matching activation, index and gate views.
        handle = (*handle[:3], source_indices[:rows], *handle[4:])
        if slots not in logged:
            logged.add(slots)
            print(
                "LIVE29_CHECKED_DISPATCH "
                + json.dumps(
                    dict(
                        rank=buf.rank,
                        slots=slots,
                        receive_bound=cap,
                        rows=rows,
                        routes=sum(counts),
                        count_source="verified_device_layout",
                    )
                ),
                flush=True,
            )
        return received[:rows], keys[:rows], gates[:rows], list(counts), handle, done

    buf.dispatch = dispatch
    buf._live29_checked_dispatch = True
