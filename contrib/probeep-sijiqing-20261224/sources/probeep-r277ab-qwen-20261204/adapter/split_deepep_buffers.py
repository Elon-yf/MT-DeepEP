"""Keep live29's single-node normal IPC buffer separate from the stock LL buffer."""
import hashlib
import inspect
import json
from pathlib import Path

DISPATCHER_SHA = "82d4df41b563f3257656d01679e5a787de19eba35ccfac3d6a1f740b6fb2e103"
BUFFER_SHA = "f0ab6034c860e07880123a404c91dd442d5f95640c0256eb335c13beeeb75212"


def sha(obj):
    return hashlib.sha256(Path(inspect.getsourcefile(obj)).read_bytes()).hexdigest()


def install(check_dispatch):
    from sglang.srt.layers.moe.token_dispatcher import deepep as d

    if sha(d.DeepEPBuffer) != DISPATCHER_SHA or sha(d.Buffer) != BUFFER_SHA:
        raise RuntimeError("unverified DeepEP dispatcher or wheel")
    # Keep the normal path's nvl IPC handle/cache separate. With two co-located
    # ranks and mode NORMAL, the wheel does not initialize the LL shmem world.
    class NormalOnly(d.DeepEPBuffer):
        _buffer = None
        _dispatch_mode = None

    seen = set()

    def qualified(impl):
        if (impl.deepep_mode != d.DeepEPMode.AUTO or
            impl.group.size() != 2 or
            (impl.hidden_size, impl.params_bytes, impl.num_experts) != (2048, 2, 128) or
            d._use_musa_ace):
            raise RuntimeError("split diagnostic requires pinned Qwen BF16 EP2 normal + LL")

    def emit(mode, buf):
        if mode not in seen:
            seen.add(mode)
            print("LIVE29_DEEPEP_BUFFER " + json.dumps({
                "mode": mode, "rank": buf.rank, "rdma_ranks": buf.runtime.get_num_rdma_ranks(),
                "nvl_bytes": buf.num_nvl_bytes, "rdma_bytes": buf.num_rdma_bytes,
                "uses_ll_memory": buf.low_latency_mode, "separate_cache": True,
            }), flush=True)

    def normal(impl):
        qualified(impl)
        NormalOnly.set_dispatch_mode_as_normal()
        buf = NormalOnly.get_deepep_buffer(
            impl.group, impl.hidden_size, impl.params_bytes, d.DeepEPMode.NORMAL,
            impl.num_max_dispatch_tokens_per_rank, impl.num_experts)
        if (buf.group is not impl.group or buf.low_latency_mode or
            buf.runtime.get_num_rdma_ranks() != 1 or buf is d.DeepEPBuffer._buffer):
            raise RuntimeError("normal buffer is not on the independent local IPC path")
        check_dispatch(buf)
        emit("prefill_normal", buf)
        return buf

    def low_latency(impl):
        qualified(impl)
        cls = d.DeepEPBuffer
        if cls._dispatch_mode not in (None, d.DeepEPDispatchMode.LOW_LATENCY):
            raise RuntimeError("stock LL buffer has already been used on a different path")
        cls.set_dispatch_mode_as_low_latency()
        if cls._buffer is None:
            import torch
            # Release the allocator's unused prefill blocks before MTShmem
            # allocates outside Torch. Model weights and KV remain live.
            torch.musa.synchronize()
            torch.musa.empty_cache()
            if callable(getattr(torch.musa, "mem_get_info", None)):
                free, total = torch.musa.mem_get_info()
                print("LIVE29_DECODE_HEAP_FREE " + json.dumps({
                    "device": torch.musa.current_device(),
                    "free_bytes": free, "total_bytes": total,
                }), flush=True)
        buf = cls.get_deepep_buffer(
            impl.group, impl.hidden_size, impl.params_bytes, d.DeepEPMode.LOW_LATENCY,
            impl.num_max_dispatch_tokens_per_rank, impl.num_experts)
        if (buf.group is not impl.group or not buf.low_latency_mode or
            buf.num_nvl_bytes or buf is NormalOnly._buffer):
            raise RuntimeError("decode must exclusively own stock low latency RDMA memory")
        emit("decode_low_latency", buf)
        return buf

    d._DeepEPDispatcherImplNormal._get_buffer = normal
    d._DeepEPDispatcherImplLowLatency._get_buffer = low_latency
