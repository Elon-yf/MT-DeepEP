"""G18 sampled BF16 runner evidence, attached to the existing clock record.

sitecustomize validates 79's triton.py before patch_triton receives the source.
The normal path calls fused_experts_none_to_triton for each *received token*
chunk. Its 35 CPU dispatch counts are routes, not padded GEMM rows. No device
value is read here. The existing clock drains after the combine event completes.
"""

from contextvars import ContextVar
from functools import wraps
from importlib import import_module
from threading import Lock

TRITON = "sglang.srt.layers.moe.moe_runner.triton"
FUSED = TRITON + "_utils.fused_moe"
_capture = ContextVar("q4ffn_capture", default=None)
_install_lock = Lock()


def _block(config):
    m = config.get("BLOCK_SIZE_M") if type(config) is dict else None
    return m if type(m) is int and m > 0 else None


def _observe(args, kwargs, result, expected):
    # The archived runner unpacks seven results; the last three can be device
    # tensors. Never coerce a config scalar, or inspect any of those tensors.
    x = args[0] if args else kwargs.get("hidden_states")
    ids = args[3] if len(args) > 3 else kwargs.get("topk_ids")
    if (getattr(x, "shape", None) != expected.shape
            or getattr(x, "dtype", None) != expected.dtype
            or getattr(ids, "shape", None) != (expected.shape[0], 8)):
        return None, "input_mismatch"
    if type(result) is not tuple or len(result) != 7:
        return None, "unknown_prepare_result"
    up, down = result[:2]
    m = _block(up)
    if m is None:
        return None, "unknown_up_m"
    if down is None:
        return m, "no_separate_down_config"
    down_m = _block(down)
    if down_m is None:
        return None, "unknown_down_m"
    if down_m != m:
        return None, "down_mismatch"
    return m, "matched"


def _install():
    # Install once in the timed worker, not once per chunk. Context-local
    # capture keeps other forwards from donating observations to this chunk.
    try:
        module = import_module(FUSED)
    except ModuleNotFoundError as exc:
        # An alternate implementation might skip this module entirely. Do
        # not swallow a missing dependency inside the real implementation.
        if exc.name and (exc.name == FUSED or FUSED.startswith(exc.name + ".")):
            return False
        raise
    if getattr(getattr(module, "_prepare_fused_moe_run", None), "_q4ffn_capture", None) is _capture:
        return True
    with _install_lock:
        prepare = getattr(module, "_prepare_fused_moe_run", None)
        if not callable(prepare):
            return False
        if getattr(prepare, "_q4ffn_capture", None) is _capture:
            return True

        @wraps(prepare)
        def wrapped(*args, **kwargs):
            result = prepare(*args, **kwargs)
            capture = _capture.get()
            if capture is not None:
                expected, seen = capture
                seen.append(_observe(args, kwargs, result, expected))
            return result

        wrapped._q4ffn_capture = _capture
        module._prepare_fused_moe_run = wrapped
        return True


def sample_chunk(configs, run, dispatch, quant, runner_config):
    installed = _install()
    seen = []
    token = _capture.set((dispatch.hidden_states, seen))
    try:
        out = run(dispatch, quant, runner_config)
    finally:
        _capture.reset(token)
    if not installed:
        observation = None, "prepare_unavailable"
    elif len(seen) != 1:
        observation = None, "multiple_prepare" if seen else "prepare_not_called"
    elif out.hidden_states.shape != dispatch.hidden_states.shape:
        observation = None, "chunk_output_mismatch"
    else:
        observation = seen[0]
    configs.append(observation)
    return out


def record(clock, dispatch, quant, output, chunk_limit, chunks, configs=None):
    """Record only returned calls between dispatch_join and combine_enter."""
    if not clock.active or not clock.sampled:
        return
    layer = len(clock.events) - 1  # Clock.start already consumed current_layer.
    if not 0 <= layer < clock.layers or len(clock.events[layer]) != 3:
        clock.meta["ffn_invalid"] = "runner outside expert interval"
        return
    if "ffn" not in clock.meta:
        clock.meta["ffn"] = [None] * clock.layers
    entries = clock.meta["ffn"]
    if entries[layer] is not None:
        clock.meta["ffn_invalid"] = "duplicate runner for layer"
        return

    x = dispatch.hidden_states
    n = x.shape[0]
    counts = dispatch.num_recv_tokens_per_expert
    # Fixed-capacity dispatch can supply a GPU tensor. Never iterate, convert
    # or reduce it on the CPU, even if it has the expected shape.
    if (type(counts) not in (list, tuple) or len(counts) != 35
            or not all(type(v) is int and v >= 0 for v in counts)):
        counts = None
    runner = "musa_grouped_gemm" if chunks is None else "triton" if chunks else "empty"
    row = dict(runner=runner, runner_returned=runner != "empty",
               recv_rows=n, output_rows=output.shape[0],
               dispatch_expert_rows=None if counts is None else list(counts),
               dispatch_routes=None if counts is None else sum(counts),
               chunk_limit=chunk_limit, chunk_rows=chunks,
               block_size_m=None, block_size_m_status=runner, padded_rows=None)
    entries[layer] = row
    if (x.shape != (n, 2048) or output.shape != x.shape or dispatch.topk_ids.shape != (n, 8)
            or quant.w13_weight.shape != (35, 1024, 2048)
            or quant.w2_weight.shape != (35, 2048, 512)
            or any(t.dtype != clock.torch.bfloat16 for t in (x, output, quant.w13_weight, quant.w2_weight))):
        row["invalid"] = "unexpected Qwen4 BF16 EP8 geometry or dtype"
    elif chunks is not None and (
            sum(chunks) != n or any(v != chunk_limit for v in chunks[:-1])
            or (chunks and not 0 < chunks[-1] <= chunk_limit)):
        row["invalid"] = "incomplete Triton chunks"
    elif counts is not None and not n <= row["dispatch_routes"] <= n * 8:
        row["invalid"] = "inconsistent dispatch route count"
    if runner == "triton":
        if "invalid" in row:
            row["block_size_m_status"] = "invalid_runner"
        elif configs is None or len(configs) != len(chunks):
            row["block_size_m_status"] = "missing_chunk_config"
        else:
            row["block_size_m_status"] = [status for _, status in configs]
            if all(type(m) is int and m > 0 for m, _ in configs):
                row["block_size_m"] = [m for m, _ in configs]


def patch_triton(src):
    """Apply after the existing pinned BF16 adapter, equally for timed A and D."""
    def one(text, before, after):
        if text.count(before) != 1:
            raise RuntimeError("unexpected G18 Triton source: " + before[:60])
        return text.replace(before, after, 1)

    normal = "    if dispatch_output.format == DispatchOutputFormat.DEEPEP_NORMAL:\n"
    src = one(src, normal, normal +
              "        _q4_chunks = [] if _q4clock.active and _q4clock.sampled else None\n"
              "        _q4_configs = [] if _q4_chunks is not None else None\n")
    grouped = ("                return DeepEPNormalCombineInput(\n"
               "                    hidden_states=run_grouped_gemm(dispatch_output, quant_info, runner_config),\n")
    src = one(src, grouped,
              "                _q4_out = run_grouped_gemm(dispatch_output, quant_info, runner_config)\n"
              "                if _q4_chunks is not None:\n"
              "                    _q4_record(_q4clock, dispatch_output, quant_info, _q4_out, None, None)\n"
              "                return DeepEPNormalCombineInput(\n"
              "                    hidden_states=_q4_out,\n")
    call = ("                chunk_output = fused_experts_none_to_triton(\n"
            "                    standard_output, quant_info, replace(runner_config, inplace=False)\n"
            "                )\n")
    src = one(src, call,
              "                if _q4_chunks is None:\n"
              + "".join("    " + line for line in call.splitlines(True)) +
              "                else:\n"
              "                    chunk_output = _q4_sample_chunk(\n"
              "                        _q4_configs, fused_experts_none_to_triton, standard_output,\n"
              "                        quant_info, replace(runner_config, inplace=False))\n")
    copied = "            output[start:end] = chunk_output.hidden_states\n"
    src = one(src, copied, copied +
              "            if _q4_chunks is not None:\n"
              "                _q4_chunks.append(standard_output.hidden_states.shape[0])\n")
    done = "        return DeepEPNormalCombineInput(\n            hidden_states=output,\n"
    src = one(src, done,
              "        if _q4_chunks is not None:\n"
              "            _q4_record(_q4clock, dispatch_output, quant_info, output, chunk_size, _q4_chunks, _q4_configs)\n"
              + done)
    return (src + "\nfrom q4clock import clock as _q4clock\n"
            "from q4ffn import record as _q4_record, sample_chunk as _q4_sample_chunk\n")
