"""Private PE-07 trial: retire a stale eager workspace before its replacement."""

import hashlib
import inspect
import json
from functools import wraps
from pathlib import Path
from textwrap import dedent, indent

_PREFILL_SHA = "93b62216f4233d4203be51eab398c6ce66664549fcaa0f7541da9086d2649878"
_COMPACT_SHA = "294d77e087a8512746192218944edef426a57d05b7d7082abacc5b04fa5b3aa5"
_REBUILD_SITE = "    if not reusable:\n        self.ffn = CompactFFN(\n"
_TAG = "LIVE29_PREFILL_WORKSPACE"


def retire_incompatible(runtime) -> int | None:
    """Drop both owners of the incompatible same-slot workspace; keep other slots."""
    slot = runtime.dispatch_slots
    stale = runtime.ffn_by_slots.get(slot)
    if runtime.ffn is not stale:
        raise RuntimeError("mismatched compact FFN workspace references")
    if stale is None:
        return None
    if stale.graph is not None or stale.stream != runtime.stream:
        raise RuntimeError("compact FFN retirement requires an eager workspace on the runtime stream")

    # The pinned forward runs on this stream, and waits for Combine on it.
    # Remove both references before any new tensors are allocated.
    padded_rows = stale.input.shape[0]
    runtime.ffn = None
    del runtime.ffn_by_slots[slot]
    return padded_rows


def _bind_rebuild(original, rebuild):
    """Bind the replacement only at the pinned constructor site."""
    source = dedent(inspect.getsource(original))
    if source.count(_REBUILD_SITE) != 1:
        raise RuntimeError("unqualified compact FFN constructor site")
    source = source.replace(
        _REBUILD_SITE,
        "    if not reusable:\n        self.ffn = rebuild(self,\n",
    )
    # Close over the helper without installing a symbol in the release module.
    factory = "def bind(rebuild):\n" + indent(source, "    ") + "    return forward\n"
    namespace = {}
    exec(compile(factory, "<live29 private prefill workspace>", "exec", dont_inherit=True),
         original.__globals__, namespace)
    return wraps(original)(namespace["bind"](rebuild))


def _verify_source(symbol, expected: str) -> None:
    path = Path(inspect.getsourcefile(symbol))
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"unqualified PE-07 runtime source: {path.name}")


def install() -> None:
    """Keep checked Dispatch and the pinned FFN kernels, changing only eager rebuilds."""
    import torch
    from probeep_runtime.musa_prefill import CompactFFN, HighThroughputExpertRuntime

    original = HighThroughputExpertRuntime.forward
    if getattr(original, "_live29_prefill_workspace", False):
        raise RuntimeError("prefill workspace trial is already installed")
    _verify_source(original, _PREFILL_SHA)
    _verify_source(CompactFFN, _COMPACT_SHA)
    logged_retirement = False

    def emit(kind, runtime, counts, recv_rows, retired_rows):
        detail = dict(
            event=kind,
            rank=runtime.rank,
            layer=getattr(runtime, "diagnostic_layer", None),
            slots=runtime.dispatch_slots,
            rebuilds=runtime.ffn_rebuilds,
            retired_padded_rows=retired_rows,
            requested_padded_rows=sum((count + 127) // 128 * 128 for count in counts),
            receive_rows=recv_rows,
        )
        print(_TAG + " " + json.dumps(detail), flush=True)

    def rebuild(runtime, counts, recv_rows, *args, **kwargs):
        nonlocal logged_retirement
        retired_rows = retire_incompatible(runtime)
        try:
            workspace = CompactFFN(counts, recv_rows, *args, **kwargs)
        except torch.OutOfMemoryError:
            emit("allocation_failed", runtime, counts, recv_rows, retired_rows)
            raise
        if retired_rows is not None and not logged_retirement:
            emit("retired", runtime, counts, recv_rows, retired_rows)
            logged_retirement = True
        return workspace

    patched = _bind_rebuild(original, rebuild)
    patched._live29_prefill_workspace = True
    HighThroughputExpertRuntime.forward = patched
    print(_TAG + " " + json.dumps(dict(event="installed", source_sha256=_PREFILL_SHA)), flush=True)
