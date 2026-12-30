"""In-memory NORMAL dispatcher adapter for the f6ade2cf Qwen4 prefill image."""
import hashlib


DEEPEP_SHA256 = "f5210c61f8bf39b8db11ce4f8d1dfe4c6c683e8be688b32de525acc29452b56f"


def _one(src, old, new):
    if src.count(old) != 1:
        raise RuntimeError(f"unexpected DeepEP NORMAL source near {old[:64]!r}")
    return src.replace(old, new, 1)


def patch_dispatch(src: str, arm: str, timing: bool) -> str:
    """Patch the pinned source only; the caller selects the prefill process."""
    if arm not in ("A", "D") or not isinstance(timing, bool):
        raise ValueError("expected A/D and a bool timing flag")
    if hashlib.sha256(src.encode()).hexdigest() != DEEPEP_SHA256:
        raise RuntimeError("f6ade2cf DeepEP source mismatch")
    start = src.index("class _DeepEPDispatcherImplNormal(")
    end = src.index("class _DeepEPDispatcherImplLowLatency(", start)
    normal = src[start:end]
    imports = ""

    # Scope both compatibility changes to the same BF16 prefill path. Neither
    # the low-latency dispatcher nor DSV41's graph/barrier guards are changed.
    hook = "    def _fixed_graph_dispatch(self):\n"
    normal = _one(normal, hook, """    def _q4_triton_normal(self):
        if not (
            _is_musa and self.deepep_mode == DeepEPMode.NORMAL
            and get_moe_runner_backend().is_triton()
            and self.deepep_output_dtype == DispatcherOutputDtype.BF16
            and self.group.size() == 8 and self.router_topk == 8
            and self.num_experts == 280 and self.num_local_experts == 35
            and self.hidden_size == 2048
        ):
            return False
        from sglang.srt.configs.model_config import is_qwen4_exp
        from sglang.srt.runtime_context import process_model_config
        return is_qwen4_exp(process_model_config().hf_config)

""" + hook)
    # DeepGEMM being installed does not mean this Triton model uses it. Ask
    # DeepEP for exact route counts, not per-expert counts rounded up to 256.
    alignment = "                if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM\n"
    normal = _one(normal, alignment, alignment + "                and not self._q4_triton_normal()\n")
    # Triton already returned weighted BF16 rows (triton.py:856). Without
    # JIT DeepGEMM native combine_a would reject these on non-DSV41 MUSA.
    passthrough = "            or (_is_musa and is_deepseek_v41_or_standalone())\n"
    normal = _one(normal, passthrough, passthrough +
                  "            or (self._q4_triton_normal() and hidden_states.dtype == torch.bfloat16)\n")

    if arm == "D":
        # This image always derives the layout in _dispatch_core. Redirect the
        # local ID tensor before capture so the communication stream sees it.
        ids = "        topk_ids = topk_ids.to(torch.int64)\n"
        normal = _one(normal, ids, ids + "        topk_ids, _ = _q4policy.route(topk_ids, None)\n")
        # The variable-capacity path returns host counts. The two graph paths
        # do not; leave their existing count handling and event ordering alone.
        recorder = ("                num_tokens_per_expert=num_tokens_per_expert,\n"
                    "            )\n\n        return (\n            recv_x,\n")
        normal = _one(normal, recorder, recorder.replace(
            "\n\n        return (", "\n            _q4policy.observe(num_recv_tokens_per_expert)\n\n        return ("))

    if timing:
        # As in G18, policy.route is charged to inclusive MoE. The two barrier
        # slots time the native helper, which can return without synchronizing.
        for combine, before, after in (
            (False, "_q4clock.start(topk_ids)", "dispatch_barrier"),
            (True, '_q4clock.mark("combine_enter")', "combine_barrier"),
        ):
            call = f"        self._musa_normal_barrier(combine={combine})\n"
            normal = _one(normal, call, f"        {before}\n" + call +
                          f'        _q4clock.mark("{after}")\n')
        output = "        return DeepEPNormalDispatchOutput(\n"
        normal = _one(normal, output, '        _q4clock.mark("dispatch_join")\n' + output)
        cleanup = "        self.handle = None\n        self.src2dst = None\n"
        normal = _one(normal, cleanup, '        _q4clock.mark("combine_join")\n' + cleanup)
        imports += "\nfrom q4clock import clock as _q4clock\n"
    if arm == "D":
        imports += "\nfrom q4probe import policy as _q4policy\n"
    return src[:start] + normal + src[end:] + imports
