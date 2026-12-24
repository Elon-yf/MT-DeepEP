"""Install the versioned BF16 normal-prefill runtime in the actual SGLang worker."""

import hashlib
import importlib
import json
import multiprocessing as mp
import os
import re
from functools import wraps
from inspect import getsourcefile
from pathlib import Path
import runpy
import sys


MODULE = "probeep_qwen_r277ab_ep2"
QWEN_SRC_SHA = "50b0cc59f83e10bc3501c570d1ce77e5c9a25af0dd2dbad6ebec41fa3ab10da8"
COMMUNICATOR_SRC_SHA = "5733ab3568e4c38d91d07af5460b044a4f08c8a48a902952a2105033fdabd783"
MODES = {
    "PROBEEP_SGLANG_FP8": "0",
    "PROBEEP_NORMAL_RELEASE_BETWEEN_BATCHES": "0",
    "PROBEEP_NORMAL_REQUIRE_DEEPEP": "1",
    "PROBEEP_NATURAL_WARMUP_FIRST": "0",
    "PROBEEP_NATURAL_SAFE_FALLBACK": "0",
    "PROBEEP_NORMAL_DISPATCH_BASE": "0",
    "PROBEEP_QWEN_LEARNED_BF16": "1",
    "PROBEEP_PLANNER_EXTENSION": MODULE,
    "PROBEEP_MUSA_REPLICA_SLOTS": "16",
    "DEEPEP_RANKS_PER_SERVER": "2",
}
GEOMETRY = dict(experts=128, topk=8, hidden=2048, intermediate=768, world=2,
                ranks_per_server=2, replica_slots=16, max_tokens=1024)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence(stage, **data):
    print("LIVE29_BF16_ENTRY " + json.dumps(dict(stage=stage, pid=os.getpid(),
          process=mp.current_process().name, **data)), flush=True)


def check_inputs():
    release = Path(os.environ["R277AB_RUNTIME"])
    inventory_sha = os.environ["R277AB_RUNTIME_INVENTORY"]
    expected_sha = os.environ["R277AB_PLANNER_SHA"]
    build = Path("/planner")
    if (release.parent != Path("/src") or
        not re.fullmatch(r"runtime-[0-9a-f]{16}", release.name) or
        Path("/work/probeep-cuda/tools/runtime_env.json").exists()):
        raise RuntimeError("wrong R277AB release or an inherited environment overlay")
    manifest = json.loads((release / "release-audited.json").read_text())
    files = manifest["files"]
    encoded = json.dumps(files, sort_keys=True).encode()
    if (hashlib.sha256(encoded).hexdigest() != inventory_sha or
        any(Path(rel).parts[0] != "probeep_runtime" or ".." in Path(rel).parts or
            digest(release / rel) != expected for rel, expected in files.items())):
        raise RuntimeError("R277AB runtime inventory mismatch")
    proof = json.loads((build / "result.json").read_text())
    if (proof.get("ok") is not True or proof.get("device_run") is not False or
        proof.get("module") != MODULE or proof.get("sha256") != expected_sha or
        any(proof["geometry"].get(k) != v for k, v in GEOMETRY.items())):
        raise RuntimeError("unqualified R277AB EP2 build")
    binary = build / "lib" / proof["so"]
    if binary.resolve().parent != build / "lib" or digest(binary) != expected_sha:
        raise RuntimeError("R277AB planner binary differs from the qualified artifact")
    return release, binary


def qualify_qwen_mode():
    from sglang.srt.layers.dp_attention import get_is_extend_in_batch, set_is_extend_in_batch
    from sglang.srt.models.qwen3_moe import Qwen3MoeSparseMoeBlock

    actual = Path(getsourcefile(Qwen3MoeSparseMoeBlock))
    if digest(actual) != QWEN_SRC_SHA:
        raise RuntimeError(f"Qwen mode scope differs from verified worker source: {actual}")
    native = Qwen3MoeSparseMoeBlock.forward
    seen = set()

    @wraps(native)
    def forward(block, hidden_states, forward_batch=None, *args, **kwargs):
        if forward_batch is None:
            raise RuntimeError("expected real Qwen ForwardBatch in live29 BF16 candidate")
        mode = forward_batch.forward_mode.name
        if mode not in ("EXTEND", "DECODE"):
            raise RuntimeError(f"unqualified scheduler mode: {mode}")
        old_flag = get_is_extend_in_batch()
        is_prefill = mode == "EXTEND"
        set_is_extend_in_batch(is_prefill)
        try:
            if mode not in seen:
                seen.add(mode)
                evidence("actual_qwen_moe", mode=mode, layer=block.layer_id,
                         hidden_rows=hidden_states.shape[0], normal_prefill=is_prefill)
            return native(block, hidden_states, forward_batch, *args, **kwargs)
        finally:
            set_is_extend_in_batch(old_flag)

    Qwen3MoeSparseMoeBlock.forward = forward


def verify_qwen_ep_sources(communicator, qwen_layer):
    for kind, expected in ((communicator, COMMUNICATOR_SRC_SHA), (qwen_layer, QWEN_SRC_SHA)):
        path = Path(getsourcefile(kind))
        if digest(path) != expected:
            raise RuntimeError(f"unqualified source for Qwen EP residual: {path}")


def activate():
    if any(k.startswith("PROBEEP_") and k not in MODES for k in os.environ):
        raise RuntimeError("unexpected inherited ProbeEP configuration")
    os.environ.update(MODES)
    # "__mp_main__" is a fresh spawn interpreter. Set paths and install here too.
    release, binary = check_inputs()
    sys.path[:0] = [str(release), str(binary.parent)]
    import torch
    import torch_musa  # noqa: F401
    planner = importlib.import_module(MODULE)
    if Path(planner.__file__).resolve() != binary:
        raise RuntimeError("unqualified EP2 planner binary")
    config = dict(planner.get_planner_config())
    if any(config.get(k) != v for k, v in GEOMETRY.items()):
        raise RuntimeError(f"unqualified planner build: {config!r}")
    if not all(callable(getattr(planner, k, None)) for k in
               ("CountsPlanner", "pack_indexed_bf16", "reduce_padded_bf16")):
        raise RuntimeError("missing BF16 planner or compact FFN entry points")
    from probeep_runtime import sglang_prefill
    from sglang.srt.layers.moe.ep_moe.layer import DeepEPMoE
    runtime = Path(sglang_prefill.__file__).resolve()
    rel = "probeep_runtime/sglang_prefill.py"
    if runtime != release / rel:
        raise RuntimeError(f"picked up unqualified ProbeEP source: {runtime}")
    before = DeepEPMoE.forward_impl
    sglang_prefill.install("probeep")
    after = DeepEPMoE.forward_impl
    if after is before or not callable(getattr(after, "_predictor_bf16_lookup", None)):
        raise RuntimeError("actual DeepEPMoE worker class did not acquire BF16 adapter")
    qualify_qwen_mode()
    from qwen_ep_residual import install as install_qwen_ep_residual
    install_qwen_ep_residual(verify_qwen_ep_sources, evidence)
    from decode_mask import install as install_decode_mask
    install_decode_mask(DeepEPMoE)
    split = Path(__file__).resolve().with_name('split_deepep_buffers.py')
    if digest(split) != '837d7acadcec15900e53ddd757ba8e96e07c3d96c02da2aec684fedcdd2da571':
        raise RuntimeError('split DeepEP buffer module changed')
    from split_deepep_buffers import install as split_buffers
    from dispatch_metadata import install as checked_dispatch
    from prefill_workspace import install as install_prefill_workspace
    install_prefill_workspace()
    split_buffers(checked_dispatch())
    from predicted_batch import install
    install(Path(os.environ['LIVE29_PREDICTION_CONTROL']))

    from probeep_runtime.compact_ffn import CompactFFN
    def eager_ffn(self, received, indices, gates):
        if self.graph is not None:
            raise RuntimeError("unexpected existing compact FFN graph")
        self.prepare_routes(indices, gates)
        self.stage_input(received)
        self.compute()
        return self.output
    CompactFFN.__call__ = eager_ffn
    evidence("eager_compact_ffn", kernels="same pack/MATE BF16 GEMM/reduce", captures=False)
    evidence("patched", runtime=str(runtime), binary=str(binary), planner=config,
             torch_version=torch.__version__, prediction_armed=False)


if __name__ in ("__main__", "__mp_main__"):
    activate()
    if __name__ == "__main__" and sys.argv[1:] != ["--verify-only"]:
        runpy.run_module("sglang.launch_server", run_name="__main__")
