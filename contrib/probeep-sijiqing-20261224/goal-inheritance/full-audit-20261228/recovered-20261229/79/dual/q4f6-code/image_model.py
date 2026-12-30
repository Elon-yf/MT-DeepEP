"""Prefill-only EPLB bridge for the f6ade2cf Qwen4 model, applied in memory."""

import hashlib
import textwrap


MODEL_SHA256 = "46455f7e81efcd95f7d8b724e6637f448ccd66a00ca1671390cfbd01a1ed341e"

# Mirror the image's Qwen3.5 lazy interface. Backend conversion can replace
# weights after load_weights, so do not retain tensors from the load phase.
_EPLB = '''        from sglang.srt.utils import LazyValue
        self._q4_check_weights = True
        self._routed_experts_weights_of_layer = LazyValue(self._q4_routed_weights)
        return loaded_params

    def _q4_routed_weights(self):
        layers = self.model.layers
        weights = {
            i: layers[i].mlp.get_moe_weights()
            for i in range(self.model.start_layer, self.model.end_layer)
            if isinstance(layers[i].mlp, Qwen2MoeSparseMoeBlock)
        }
        if set(weights) != set(range(40)):
            raise RuntimeError("Qwen4 EPLB requires all 40 routed layers")
        for i, tensors in weights.items():
            experts = layers[i].mlp.experts
            expected = {experts.w13_weight.data_ptr(), experts.w2_weight.data_ptr()}
            if (len(expected) != 2 or len(tensors) != 2
                    or {t.data_ptr() for t in tensors} != expected
                    or any(t.dtype != torch.bfloat16 or t.shape[0] != 35 for t in tensors)):
                raise RuntimeError(f"Qwen4 EPLB weight layout mismatch at layer {i}")
        logger.info("Q4_EPLB_READY layers=40 slots=35 bf16 w13/w2 aliases verified")
        return weights

    @property
    def routed_experts_weights_of_layer(self):
        return self._routed_experts_weights_of_layer.value
'''


def patch_model(src: str, arm: str, timing: bool) -> str:
    """Expose routed weights and log epoch zero before the first forward."""
    if arm not in ("A", "D") or not isinstance(timing, bool):
        raise ValueError("Expected prefill arm A/D and a boolean timing flag")
    if hashlib.sha256(src.encode()).hexdigest() != MODEL_SHA256:
        raise RuntimeError("Unexpected f6ade2cf Qwen4 source or duplicate patch")

    entry = "        output = super().forward(\n"
    end = "        hc_hidden_states = self.model.last_hc_hidden_states\n"
    loaded = "        return loaded_params\n"
    if any(src.count(anchor) != 1 for anchor in (entry, end, loaded)):
        raise RuntimeError("Unexpected Qwen4 forward/load_weights boundary")
    start = src.index(entry)
    stop = src.index(end, start)
    # Check fresh aliases immediately, independently of the lazy EPLB view.
    check = f"""        if self._q4_check_weights:
            self._q4_routed_weights()
            log_layout({arm!r}, 0)
            self._q4_check_weights = False
"""
    forward = src[start:stop]
    imports = "\nfrom gain_patch import log_layout\n"
    if timing:
        imports += "from q4clock import clock as _q4clock\n"
        forward = (
            "        _q4clock.begin_forward(input_ids.shape[0])\n"
            "        try:\n"
            + textwrap.indent(forward, "    ")
            + "        finally:\n"
            "            _q4clock.end_forward()\n"
        )
    return src[:start] + check + forward + src[stop:].replace(loaded, _EPLB, 1) + imports
