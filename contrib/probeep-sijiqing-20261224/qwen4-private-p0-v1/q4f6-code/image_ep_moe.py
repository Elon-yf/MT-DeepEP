"""Select the image's existing DeepEP/Triton runner for Qwen4 BF16 prefill."""
import hashlib


EP_MOE_SHA256 = "21eb6aac899a3268060dc18424fd355d0ce5a7c925076bfc69e8221921e5e078"

_Q4_RUNNER = '''
def _q4_native_triton(layer):
    # FusedMoE.__init__ has already constructed both the dispatcher and
    # runner. Only the legacy, unquantized NORMAL fallback needs redirection.
    if not (
        _is_musa and layer.quant_config is None
        and get_moe_a2a_backend().is_deepep() and get_deepep_mode().is_normal()
        and get_moe_runner_backend().is_triton()
        and envs.SGLANG_MUSA_DEEPEP_PREFILL_ONLY.get()
        and layer.moe_ep_size == 8 and layer.moe_tp_size == 1
        and layer.num_experts == 280 and layer.num_local_experts == 35
        and layer.num_fused_shared_experts == 0 and layer.top_k == 8
        and layer.hidden_size == 2048 and layer.intermediate_size_per_partition == 512
        and layer.w13_weight.dtype == layer.w2_weight.dtype == torch.bfloat16
    ):
        return False
    from sglang.srt.configs.model_config import is_qwen4_exp
    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
    from sglang.srt.runtime_context import get_disagg, get_exec, process_model_config

    if not (
        get_disagg().disaggregation_mode == "prefill"
        and get_exec().moe.deepep_dispatcher_output_dtype == "bf16"
        and is_qwen4_exp(process_model_config().hf_config)
        and isinstance(layer.quant_method, UnquantizedFusedMoEMethod)
    ):
        return False
    if not (layer.runner.runner_backend.is_triton() and layer.runner.fused_func is not None):
        raise RuntimeError("Qwen4 BF16 prefill requires the registered DeepEP Triton runner")
    return True

'''


def patch_ep_moe(src: str, arm: str, timing: bool) -> str:
    """Change only the unsupported legacy fallback, identically in both arms."""
    if arm not in ("A", "D") or type(timing) is not bool:
        raise ValueError("expected prefill arm A/D and bool timing")
    if hashlib.sha256(src.encode()).hexdigest() != EP_MOE_SHA256:
        raise RuntimeError("unexpected f6ade2cf DeepEPMoE source or duplicate patch")
    old = "        else:\n            self.deprecate_flag = False\n"
    if src.count(old) != 1:
        raise RuntimeError("unexpected DeepEPMoE legacy fallback")
    return src.replace(old, old.replace("= False", "= _q4_native_triton(self)"), 1) + _Q4_RUNNER
