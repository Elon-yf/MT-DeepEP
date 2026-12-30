"""Retain the local residual contract of Qwen rows returned by EP Combine."""

from functools import wraps


def protect(communicator, scattered, emit):
    """Disjoint token rows cannot be all-reduced as if they were TP partials."""
    modes, ctx = communicator.layer_scatter_modes, communicator._context
    if ((modes.mlp_mode, modes.middle_residual_mode) != (scattered, scattered)
            or (ctx.tp_size, ctx.attn_tp_size, ctx.attn_cp_size, ctx.attn_dp_size) != (2, 2, 1, 1)):
        return

    native = communicator.should_fuse_mlp_allreduce_with_next_layer
    if "should_fuse_mlp_allreduce_with_next_layer" in vars(communicator):
        raise RuntimeError("unexpected Qwen LayerCommunicator fusion override")

    @wraps(native)
    def use_fusion(batch):
        mode = batch.forward_mode.name
        if mode not in ("EXTEND", "DECODE"):
            return native(batch)
        # DeepEP Combine has already summed the expert contributions to each
        # local token. The ordinary postprocess keeps the two EP shards local,
        # or gathers the final layer's complete rows for the model output.
        if mode not in emit.seen:
            emit.seen.add(mode)
            emit(mode, ctx.tp_rank, native(batch))
        return False

    communicator.should_fuse_mlp_allreduce_with_next_layer = use_fusion


def install(verify, emit):
    from sglang.srt.layers.communicator import LayerCommunicator, ScatterMode
    from sglang.srt.layers.moe.ep_moe.layer import DeepEPMoE
    from sglang.srt.models.qwen3_moe import Qwen3MoeDecoderLayer

    verify(LayerCommunicator, Qwen3MoeDecoderLayer)
    native = Qwen3MoeDecoderLayer.__init__

    def receipt(mode, rank, stock_fusion):
        emit("qwen_ep_residual", mode=mode, rank=rank, stock_fusion=stock_fusion,
             selected_fusion=False, layout="disjoint_ep_source_rows")

    receipt.seen = set()

    @wraps(native)
    def initialize(layer, *args, **kwargs):
        native(layer, *args, **kwargs)
        moe = layer.mlp
        if (isinstance(getattr(moe, "experts", None), DeepEPMoE)
                and moe.ep_size == 2 and moe.tp_size == 1):
            protect(layer.layer_communicator, ScatterMode.SCATTERED, receipt)

    Qwen3MoeDecoderLayer.__init__ = initialize
