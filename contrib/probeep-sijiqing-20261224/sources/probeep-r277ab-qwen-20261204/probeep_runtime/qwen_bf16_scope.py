"""Bind all adjacent Qwen predictors to one qualified eager root forward."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

_active = ContextVar("probeep_qwen_bf16_targets", default=None)


@dataclass(frozen=True)
class TargetBinding:
    experts: object
    runtime: object


class EagerTargets:
    def __init__(self, batch, key, bindings):
        self.batch, self.key = batch, key
        self.by_layer = {b.experts.layer_id: b for b in bindings}
        self.runtime_ids = {id(b.runtime) for b in bindings}
        if not bindings or len(self.by_layer) != len(bindings) or len(self.runtime_ids) != len(bindings):
            raise ValueError("each target needs its own expert module and runtime")
        if any(
            identity != b.runtime.diagnostic_layer
            or getattr(b.runtime, "_predictor_quarantined", False)
            for identity, b in self.by_layer.items()
        ):
            raise RuntimeError("unqualified predictor target runtime")
        self.consumed = set()

    def consume(self, runtime, layer, root):
        target = self.by_layer.get(layer.layer_id)
        if target is None:
            if id(runtime) in self.runtime_ids:
                raise RuntimeError("runtime reused by a different layer")
            return {}
        if (target.experts is not layer or target.runtime is not runtime or
                root is None or root.forward_batch is not self.batch):
            raise RuntimeError("different layer, runtime, or root ForwardBatch at real route")
        if layer.layer_id in self.consumed:
            raise RuntimeError("target real route called twice in one forward")
        self.consumed.add(layer.layer_id)
        return {"prediction_batch_key": self.key}

    def finish(self):
        if self.consumed != self.by_layer.keys():
            raise RuntimeError(f"actual targets bypassed: {sorted(self.by_layer.keys() - self.consumed)}")
        if any(b.runtime.predictor_replica.ticket is not None for b in self.by_layer.values()):
            raise RuntimeError("unretired transfer after the real target forward")


def options_for_target(runtime, layer, root):
    active = _active.get()
    return active.consume(runtime, layer, root) if active is not None else {}


@contextmanager
def eager_targets(batch, key, bindings):
    """One root and one batch key, with separate runtime and ticket per target."""
    from .sglang_prefill import (
        _normal_graph_capture_active,
        current_normal_root_forward,
        normal_root_forward_scope,
    )

    if (_active.get() is not None or current_normal_root_forward() is not None or
            _normal_graph_capture_active() or batch.forward_mode.name != "EXTEND"):
        raise RuntimeError("prediction requires one isolated eager Prefill root")
    active = EagerTargets(batch, key, bindings)
    token = _active.set(active)
    try:
        with normal_root_forward_scope(batch):
            yield
        active.finish()
    except BaseException:
        for binding in active.by_layer.values():
            binding.runtime._predictor_quarantined = True
        raise
    finally:
        _active.reset(token)
