"""Pinned f6ade2cf prefill adapters. No QSA, cache or rotary fallbacks."""
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import linecache
import os
from pathlib import Path
import sys
import textwrap

TARGETS = {
    "sglang.srt.eplb.expert_distribution": "image_reduce.patch_recorder",
    "sglang.srt.layers.attention.qwen_sparse_attn_backend": "gain_patch.patch_attention",
    "sglang.srt.layers.moe.ep_moe.layer": "image_ep_moe.patch_ep_moe",
    "sglang.srt.models.qwen4_exp": "image_model.patch_model",
    "sglang.srt.models.qwen2_moe": "gain_patch.patch_moe",
    "sglang.srt.layers.moe.token_dispatcher.deepep": "image_dispatch.patch_dispatch",
    "sglang.srt.eplb.eplb_manager": "image_eplb.patch_eplb",
    "sglang.srt.eplb.expert_location_updater": "image_eplb.patch_updater",
    "sglang.srt.layers.moe.moe_runner.triton": "gain_patch.patch_ffn",
    "sglang.srt.managers.io_struct": "image_control.patch_io",
    "sglang.srt.managers.scheduler": "image_control.patch_scheduler",
    "sglang.srt.managers.tokenizer_control_mixin": "image_control.patch_tokenizer",
    "sglang.srt.entrypoints.http_server": "image_control.patch_http"
}

PINS = {
    "sglang.srt.eplb.expert_distribution": "33861a7b6af9a10543eb8c4b31c49044612496543470bba6ee05d03e7073893c",
    "sglang.srt.layers.quantization.unquant": "a605a3f1a8294ae72d9f98a1275019c06985f8a4af326f4b37afdb7dcc9db2a0",
    "sglang.srt.layers.attention.qsa.config": "8b444a0b47c09af9eb25645e36d3e513d3edc4d99a8a1dc130a37c8f2dd07b36",
    "sglang.srt.eplb.eplb_algorithms.deepseek_vec": "573cb921aaee6b5560547ce304d65a555fefb752d8d412ed273ecf9b307bd359",
    "sglang.srt.hardware_backend.musa.jit_kernel.tilelang.qsa.full_prefill": "5935ce95ff3a6e11fdf81bae8c9dff4b788a3c839ed0145da4cfd2a30560207d",
    "sglang.srt.layers.moe.fused_moe_triton.layer": "ef206c657a684a8319ea88dd86da060d19466c8ea690b18d8db9dfc5a9bc4e21",
    "sglang.srt.layers.moe.ep_moe.layer": "21eb6aac899a3268060dc18424fd355d0ce5a7c925076bfc69e8221921e5e078",
    "sglang.srt.models.qwen4_exp": "46455f7e81efcd95f7d8b724e6637f448ccd66a00ca1671390cfbd01a1ed341e",
    "sglang.srt.models.qwen2_moe": "29e69fe81a7136e75c6e376d5b719b3a58830dde4a95d77ec8cfcfb812b4ed6d",
    "sglang.srt.layers.moe.token_dispatcher.deepep": "f5210c61f8bf39b8db11ce4f8d1dfe4c6c683e8be688b32de525acc29452b56f",
    "sglang.srt.eplb.eplb_manager": "731e16230a38dafaa855663762be658f7a06997bba1ff75482359027e870c18e",
    "sglang.srt.eplb.expert_location_updater": "786533e65bf662207d8046e64bce3a2562ded37c58c967aac446ab64501c8a15",
    "sglang.srt.layers.moe.moe_runner.triton": "b0f4ac636dda2c9d0b4d7bf30e5b5939da8f82bf45319b7d4566b98f678d4fe4",
    "sglang.srt.managers.io_struct": "24f891dac4eb38f670be3244e0135bcf77a53bab646a598d7cd47e0922340f60",
    "sglang.srt.managers.scheduler": "0edc5d805edaee13f9c0eed7956c455e86b1fb230469b90348c4d1869bf06a79",
    "sglang.srt.managers.tokenizer_control_mixin": "8a57a3710fac18cfdcc5b47249127ea43d44bf41d590e44ef8667ff59e3d7697",
    "sglang.srt.entrypoints.http_server": "05174a395634a9062502eecaef2a0085d9d7df527cb09aa8c340a5914be62001",
    "sglang.srt.layers.attention.qwen_sparse_attn_backend": "b762f7caceb1d54ebef451fe296a2127369fe44758a60018779caa4dcfe5081c",
    "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe": "fbd333f175b093d3c8b2347ce271659ddd037eafac550babc56f30a575473a47",
    "sglang.srt.eplb.expert_location": "61e236a58edd697c568bbc4489f16340cd227437a35ed2abe673033fa427eb9b",
    "sglang.srt.eplb.eplb_algorithms.__init__": "69f58f4c8c7e6eb9dc70dd124cc9b3564dbabfda6318d1b66d658822ccbdf323",
    "sglang.srt.layers.moe.topk": "4ca3b3d24d3e3a4c1a7f25adeea4b2e125e1d3e77475f90886916156d3bd37d9"
}

def log_layout(arm, epoch):
    # This CPU table is updated by ExpertLocationMetadata.update, along with
    # the device table. Do not add device transfers or collectives to serving.
    from sglang.srt.distributed.parallel_state import get_moe_ep_group
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

    ep = get_moe_ep_group()
    table = get_global_expert_location_metadata().physical_to_logical_map_cpu
    if tuple(table.shape) != (40, 280) or len(ep.ranks) != 8:
        raise RuntimeError("Q4 diagnostic expects 40 layers, 280 slots, EP8")
    digest = hashlib.sha256(table.numpy().tobytes()).hexdigest()
    print(f"Q4_LAYOUT arm={arm} epoch={epoch} rank={ep.rank_in_group} "
          f"shape=40x280 sha256={digest}", flush=True)
    if os.environ.get("Q4CLOCK_DIR"):
        from q4clock import clock
        clock.layout = (epoch, digest)


def _wrap(src, first, last, before, after):
    if src.count(first) != 1 or src.count(last) != 1:
        raise RuntimeError("unexpected Q4 prefill call boundary")
    begin = src.index(first)
    end = src.index(last, begin)
    call = src[begin:end]
    return (src[:begin] + before + "        try:\n" + textwrap.indent(call, "    ")
            + "        finally:\n" + after + src[end:])


def patch_moe(src, arm, timing):
    if not timing and arm == "A":
        return src
    start = ("        final_hidden_states = self.experts(\n"
             "            hidden_states=hidden_states,\n"
             "            topk_output=topk_output,\n"
             "        )\n")
    before = tail = imports = ""
    if timing:
        before = "        _q4clock.layer(self.layer_id)\n"
        tail = "            _q4clock.leave(self.layer_id)\n"
        imports = "\nfrom q4clock import clock as _q4clock\n"
    if arm == "D":
        before += "        _q4policy.layer(self.layer_id)\n"
        tail = "            _q4policy.restore()\n" + tail
        imports += "\nfrom q4probe import policy as _q4policy\n"
    return _wrap(src, start, '        trace_sync("post_experts")\n', before, tail) + imports


def patch_attention(src, arm, timing):
    """Record only successful full-prefill returns; preserve all native branches."""
    if not timing:
        return src
    marker = ("                    _indices_sorted=full_indices_sorted,\n"
              "                )\n"
              "                return self._pad_extend_output(output, num_output_rows)\n")
    if src.count(marker) != 1:
        raise RuntimeError("unexpected TileLang full-prefill exit")
    note = ('                if _q4clock.active and _q4clock.sampled:\n'
            '                    _q4clock.meta.setdefault("qsa_full", []).append({\n'
            '                        "layer": int(layer.layer_id), "rows": int(q.shape[0]),\n'
            '                        "q_shape": list(q.shape), "topk_shape": list(topk_indices.shape),\n'
            '                        "device": _qsa_device_type(q), "kv_dtype": str(k.dtype),\n'
            '                        "dtype": str(q.dtype), "fp8_compute": fp8_full_prefill,\n'
            '                        "prefix_free": not any(prefix_lens),\n'
            '                    })\n')
    return (src.replace(marker, marker.replace("                return ", note + "                return "))
            + "\nfrom q4clock import clock as _q4clock\n")


def patch_ffn(src, arm, timing):
    if not timing:
        return src
    from q4ffn import patch_triton
    return patch_triton(src)


def transform(name, raw, arm, timing):
    if arm not in ("A", "D") or type(timing) is not bool:
        raise ValueError("invalid Qwen4 prefill mode")
    if hashlib.sha256(raw).hexdigest() != PINS[name]:
        raise RuntimeError(f"f6ade2cf image source mismatch: {name}")
    if name not in TARGETS:
        return raw.decode()
    owner, fn = TARGETS[name].split(".")
    return getattr(importlib.import_module(owner), fn)(raw.decode(), arm, timing)


def preflight(root, arm, timing=True):
    """Verify native dependencies too. No model imports, accelerator work or writes."""
    checked = {}
    for name in PINS:
        path = root.joinpath(*name.split(".")[2:]).with_suffix(".py")
        raw = path.read_bytes()
        cooked = transform(name, raw, arm, timing)
        compile(cooked, str(path), "exec", dont_inherit=True)
        checked[name] = hashlib.sha256(cooked.encode()).hexdigest()
    return checked


class ImageLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, arm, timing):
        self.arm, self.timing = arm, timing

    def find_spec(self, fullname, path, target=None):
        if fullname not in TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if not spec or not spec.origin or not spec.origin.endswith(".py"):
            raise ImportError(f"expected f6ade2cf Python source: {fullname}")
        return importlib.util.spec_from_file_location(fullname, spec.origin, loader=self)

    def exec_module(self, module):
        path = Path(module.__file__)
        src = transform(module.__name__, path.read_bytes(), self.arm, self.timing)
        linecache.cache[str(path)] = (len(src), None, src.splitlines(True), str(path))
        exec(compile(src, str(path), "exec", dont_inherit=True), module.__dict__)


def install():
    env = os.environ
    if "Q4_IMAGE_PORT" not in env:
        return
    arm = env.get("Q4_ARM")
    if (env.get("Q4_IMAGE_PORT") != "f6ade2cf" or not __debug__
            or arm not in ("A", "D") or env.get("Q4_PROBEEP") != str(int(arm == "D"))
            or env.get("SGLANG_EPLB_MANUAL_ONCE") != "1"
            or env.get("Q4CLOCK_RUN") != "q4f6" + arm.lower()
            or not os.path.isabs(env.get("Q4CLOCK_DIR", ""))
            or not os.path.isabs(env.get("Q4_LAYOUT_FILE", ""))
            or env.get("YF_Q4_CACHE_FIX") == "1"):
        raise RuntimeError("invalid f6ade2cf prefill arm, paths or loader settings")
    if any(name in sys.modules for name in TARGETS) or any(
            isinstance(finder, ImageLoader) for finder in sys.meta_path):
        raise RuntimeError("late or duplicate f6ade2cf patch install")
    sys.meta_path.insert(0, ImageLoader(arm, True))
