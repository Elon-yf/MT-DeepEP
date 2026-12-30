"""Bind a captured EXTEND to its synchronous, pinned SGLang ScheduleBatch.

The observer runs only on diagnostic P workers.  It never reads device data:
the caller already copied the original ordered pool indices after the forward.
"""
from contextvars import ContextVar
from functools import wraps
from threading import get_ident


_SCHED = "sglang.srt.managers.scheduler"
_WORKER = "sglang.srt.managers.tp_worker"
_RUNNER = "sglang.srt.model_executor.model_runner"
_BATCH = "sglang.srt.model_executor.forward_batch_info"
_PINS = {
    _SCHED: "6819de4091d638f9b80db6f6b28664c7758348d6b1bd194a6224ef12137779a2",
    _WORKER: "a6677b9d4a5a0c6011c01931f36c7c18f5ba3f8ea077645acd3845ae264b87e2",
    _RUNNER: "fb63b0106fb4a974ce49dff45f14b82445d62ac776b6b372be055632d6d00aca",
    _BATCH: "655da9b7a603dee755f89b04e397d782d5cdea74a4499d8a51bf978c5530d42d",
}
_scope = ContextVar("ep2_scheduled_requests", default=None)


class _Frame:
    __slots__ = ("batch", "rows", "thread", "closed")

    def __init__(self, batch):
        # Preserve the actual requests: run_batch may assign slots later.
        # Startup probes that never bind a trace need no client identity.
        self.batch = batch
        self.rows = tuple((r, getattr(r, "req_pool_idx", None), getattr(r, "rid", None),
                           getattr(r, "bootstrap_room", None)) for r in batch.reqs)
        self.thread = get_ident()
        self.closed = False


def bind(layout):
    """Consume exactly one live schedule snapshot, without reordering its rows."""
    frame = _scope.get()
    if frame is None or frame.closed or frame.thread != get_ident():
        raise RuntimeError("no unique live EP2 schedule")
    frame.closed = True
    if (not frame.rows or type(layout) is not dict or "rids" in layout or "rooms" in layout
            or type(layout.get("req_pool_indices")) is not list
            or len(layout["req_pool_indices"]) != len(frame.rows)
            or ("lengths" in layout and len(layout["lengths"]) != len(frame.rows))):
        raise RuntimeError("ambiguous EP2 batch layout")
    reqs, initial, rids, rooms = zip(*frame.rows)
    slots = tuple(getattr(r, "req_pool_idx", None) for r in reqs)
    if (not all(type(i) is int and 0 <= i < 2**31 for i in slots)
            or not all(i is None or (type(i) is int and i == slot) for i, slot in zip(initial, slots))
            or not all(type(i) is int for i in layout["req_pool_indices"])
            or tuple(layout["req_pool_indices"]) != slots
            or not all(type(r) is str and 0 < len(r) <= 256 and r.isascii()
                       and r.isprintable() and " " not in r for r in rids)
            or not all(type(n) is int and 0 < n < 2**63 for n in rooms)
            or len(frame.batch.reqs) != len(reqs)
            or not all(r is current and type(getattr(r, "rid", None)) is str and r.rid == rid
                       and type(getattr(r, "bootstrap_room", None)) is int and r.bootstrap_room == room
                       for r, current, rid, room in zip(reqs, frame.batch.reqs, rids, rooms))
            or any(len(set(column)) != len(frame.rows) for column in (slots, rids, rooms))):
        raise RuntimeError("invalid or mismatched EP2 scheduled identities")
    layout.update(rids=list(rids), rooms=list(rooms))


def install():
    """Install once, before ep2_attach replaces ModelRunner.forward_extend."""
    from native_sources import _owned_symbol, _source_module

    modules = {name: _source_module(name, pin) for name, pin in _PINS.items()}
    scheduler, worker, runner, batch_info = (modules[k][0] for k in (_SCHED, _WORKER, _RUNNER, _BATCH))
    for name, method, first in ((_SCHED, "Scheduler.run_batch", 3002),
                                (_WORKER, "TpModelWorker.forward_batch_generation", 447),
                                (_RUNNER, "ModelRunner._forward_raw", 3457),
                                (_RUNNER, "ModelRunner.forward_extend", 3241)):
        fn = _owned_symbol(modules, name, method)
        code = getattr(fn, "__code__", None)
        if (code is None or code.co_filename != str(modules[name][1])
                or code.co_firstlineno != first or fn.__qualname__ != method):
            raise RuntimeError("unqualified EP2 schedule method")
    if not runner.ForwardBatch is worker.ForwardBatch is batch_info.ForwardBatch:
        raise RuntimeError("unqualified EP2 ForwardBatch")
    native = scheduler.Scheduler.run_batch

    @wraps(native)
    def run_batch(self, batch, *args, **kwargs):
        if (_scope.get() is not None or type(self) is not scheduler.Scheduler
                or type(batch) is not scheduler.ScheduleBatch
                or type(self.tp_worker) is not worker.TpModelWorker
                or self.model_worker is not self.tp_worker
                or type(self.tp_worker.model_runner) is not runner.ModelRunner
                or self.server_args.disable_overlap_schedule is not True):
            raise RuntimeError("ambiguous EP2 Scheduler path")
        frame = _Frame(batch)
        token = _scope.set(frame)
        try:
            return native(self, batch, *args, **kwargs)
        finally:
            frame.closed = True
            _scope.reset(token)

    scheduler.Scheduler.run_batch = run_batch
