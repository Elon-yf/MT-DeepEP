"""Opt-in, owner-thread observation of D warmup. No service hook or device wait.

Bind before the first warm EXTEND on a freshly created Sidecar. Observe only
between forwards. The caller owns the boundary and must stop submitting during
each sample. No inference about native streams, KV completion or future work.
"""
from threading import get_ident


class WarmProbe:
    def __init__(self, side):
        if (side.arm != "D" or get_ident() != side._owner or side._stopped or side.fault is not None
                or side._prediction_job is not None or side._prediction_task is not None
                or side._queued is not None or side._queued_task is not None or side.last is not None):
            raise ValueError("need the owner of a fresh D sidecar")
        self.side = side
        self.jobs = {"prediction": [], "sender": []}
        self.events = {"snapshot": [], "candidate": []}
        self._hooks = []
        self._closed = False
        try:
            self._watch(side.learned, "capture", "snapshot", "ready")
            self._watch(side.learned, "predict", "candidate", "candidate_ready")
            self._watch(side.pool, "submit", "prediction")
            self._watch(side.sender, "submit", "sender")
        except BaseException:
            self.close()
            raise

    def _watch(self, obj, name, kind, field=None):
        namespace = vars(obj)
        original = getattr(obj, name)
        if getattr(original, "_warm_probe", False):
            raise ValueError("duplicate warm observer")
        records = self.events[kind] if field else self.jobs[kind]

        def record(*args, **kwargs):
            result = original(*args, **kwargs)
            # Never keep the snapshot tensor, output IDs, Window or batch.
            records.append(getattr(result, field) if field else result)
            return result

        record._warm_probe = True
        self._hooks.append((obj, name, record, name in namespace, namespace.get(name)))
        setattr(obj, name, record)

    def close(self):
        """Remove only our own wrappers; never join a worker or drain a stream."""
        if get_ident() != self.side._owner:
            raise RuntimeError("wrong warm observer owner")
        self._closed = True
        for obj, name, wrapper, had_local, saved in reversed(self._hooks):
            if vars(obj).get(name) is wrapper:
                if had_local:
                    setattr(obj, name, saved)
                else:
                    delattr(obj, name)
        self._hooks.clear()

    def observe(self):
        m = self.side
        if (self._closed or get_ident() != m._owner or m._stopped or m.fault is not None
                or any(getattr(obj, name, None) is not wrapper for obj, name, wrapper, _, _ in self._hooks)):
            return "unknown"
        try:
            # A predictor can still populate the sender list, even after its
            # mailbox was cleared. Inspect the producer before its consumers.
            for kind in ("prediction", "sender"):
                for future in self.jobs[kind]:
                    if not future.done():
                        return kind
                    if future.cancelled() or future.exception() is not None:
                        return "unknown"
            if (not self.events["snapshot"] or not self.jobs["prediction"] or m.fault is not None
                    or m.lane.locked() or any(v is not None for v in
                    (m._prediction_job, m._prediction_task, m._queued, m._queued_task))):
                return "unknown"
            # An expired prediction can lose its Future before the producer
            # stream has completed the owned copy. Cover every captured batch.
            for kind in ("snapshot", "candidate"):
                for event in self.events[kind]:
                    ready = event.query()
                    if ready is not True:
                        return kind if ready is False else "unknown"
            if m.last is not None:
                ready = m.last.ready.query()
                if ready is not True:
                    return "transfer" if ready is False else "unknown"
            for bank in m.landing.values():
                for event in bank.fence:
                    if event is not None:
                        ready = event.query()
                        if ready is not True:
                            return "reader_or_copy" if ready is False else "unknown"
        except Exception:
            return "unknown"
        return "tracked_clear"
