"""Send arbitration for a serialized Qwen BF16 EXTEND on one EP2 prefill group.

One coordinator owns a group's send order. A candidate names the layer whose
weights are copied, not the layer where the decision is made. A transport
must validate live generation, version, slot safety and EP-wide agreement at
acceptance. Neither an enqueue nor a ticket proves the transfer is ready.
The physical route and cache transaction remain the runtime's responsibility.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from threading import Condition, Thread
from time import monotonic_ns


@dataclass(frozen=True)
class Candidate:
    layer: int
    destination: int
    slot: int
    expert: int
    generation: int = 0
    rows: int = 0

    def __post_init__(self):
        if (any(type(x) is not int or x < 0 for x in self.key)
                or self.layer > 47 or self.destination > 1
                or not 64 <= self.slot < 80 or self.expert >= 128
                or self.expert // 64 == self.destination):
            raise ValueError("invalid Qwen EP2 replica candidate")

    @property
    def key(self):
        return self.layer, self.destination, self.slot, self.expert, self.generation, self.rows

    def conflicts(self, other):
        # A physical slot stays pinned even if the logical cache generation advances.
        return (self.layer == other.layer and self.destination == other.destination
                and (self.slot == other.slot or self.expert == other.expert))


def predicted_candidates(layer, generation, replica_expert, slot_count, residents):
    """Expand the original highest-valid-row rule to successive vacant slots.

    Pass host snapshots from the independent predictor planner. Never evict
    live residents. The transport rechecks these preconditions at submission.
    """
    if not 1 <= layer <= 47 or any(len(rows) != 2 for rows in
                                   (replica_expert, slot_count, residents)):
        raise ValueError("expected an adjacent target and two EP shards")
    candidates = []
    for dst, (experts, counts, bank) in enumerate(zip(replica_expert, slot_count, residents)):
        if len(experts) != 16 or len(counts) != 80 or len(bank) != 16:
            raise ValueError("expected 64 owners and 16 replica slots per rank")
        free = iter(i for i, expert in enumerate(bank, 64) if expert < 0)
        seen = set(bank)
        # Primary order matches PredictorReplica.submit_prediction: -n, dst, expert.
        for n, expert in sorted(zip(counts[64:], experts), key=lambda p: (-p[0], p[1])):
            if n <= 0 or expert in seen or not 0 <= expert < 128 or expert // 64 == dst:
                continue
            slot = next(free, None)
            if slot is None:
                break
            seen.add(expert)
            candidates.append(Candidate(layer, dst, slot, expert, generation, n))
    return tuple(sorted(candidates, key=lambda c: (-c.rows, c.destination, c.expert)))


def native_candidates(layer, update, *, version=None):
    """Read only the cold sends in a native ReplicaUpdate, preserving their order."""
    if update is None:
        return ()
    if version is not None and update.weight_version != version:
        raise ValueError("stale native weight version")
    return tuple(Candidate(layer, dst, slot, expert, update.generation)
                 for dst, slot, expert in update.transfers)


@dataclass(frozen=True, eq=False)
class Window:
    # A local capability: identical counters on P79 and P83 are independent.
    # Cross-rank transports compare the scalar fields, not object identity.
    batch: str
    layer: int
    version: int
    epoch: int


@dataclass(frozen=True)
class Ticket:
    window: Window
    seq: int
    kind: str
    candidate: Candidate


@dataclass(frozen=True)
class Observation:
    submitted: tuple[Ticket, ...]
    ready: tuple[Ticket, ...]
    inflight: tuple[Ticket, ...]
    remaining_native: tuple[Candidate, ...]
    remaining_predicted: tuple[Candidate, ...]
    phase: str
    prediction_done: bool
    error: str | None


@dataclass
class _State:
    phase: str = "predict"
    prediction_done: bool = False
    error: str | None = None
    native: tuple = ()
    predicted: tuple = ()
    submitted: list = field(default_factory=list)
    ready: list = field(default_factory=list)
    retired: bool = False


def _menu(values, layer):
    result = []
    for c in values:
        if not isinstance(c, Candidate) or c.layer != layer:
            raise ValueError("wrong weight layer for candidate")
        if c in result:
            continue
        if any(c.conflicts(other) for other in result):
            raise ValueError("duplicate expert or conflicting destination slot")
        result.append(c)
    return tuple(result)


class AsyncHotspots:
    """A bounded predictor and a separate send arbiter. A bypasses this object.

    predict(snapshot) runs off the forward thread. Supply owned effective rows
    with producer ordering, not a borrowed residual. Do not put a collective
    in a locally droppable prediction unless the peer uses the same schedule.
    choose(native, predicted) is invoked off-path for mixed menus only. It
    returns one member or None to defer. No same-layer CRAFT price is reused.
    If unset, native order is preserved as a diagnostic fallback, not a score.

    try_submit(ticket) must ONLY perform an atomic, nonblocking admission to
    an immediately free transport slot. It runs in the short cutoff critical
    section; no waiting, GPU work, collectives, Python callbacks into this
    manager or speculative queues. False means nothing started. An ambiguous
    exception faults the manager to avoid replaying a possibly live write.
    """

    def __init__(self, predict, try_submit, *, choose=None, max_inflight=1,
                 max_per_window=32, max_pending=1, trace=False, max_events=4096):
        if any(type(n) is not int or n < 1 for n in
               (max_inflight, max_per_window, max_pending, max_events)):
            raise ValueError("positive integer limits required")
        self.predict = predict
        self.try_submit = try_submit
        self.choose = choose
        self.max_inflight = max_inflight
        self.max_per_window = max_per_window
        self._cv = Condition()
        self._requests = deque(maxlen=max_pending)
        self._events = deque(maxlen=max_events) if trace else None
        self.dropped_events = 0
        self._states = {}
        self._active = None
        self._inflight = set()
        self._held = set()
        self._epoch = self._seq = self._revision = 0
        self._closed = False
        self._fault = None
        self._workers = (Thread(target=self._predict, name="ep2-predict", daemon=True),
                         Thread(target=self._arbitrate, name="ep2-send", daemon=True))
        for worker in self._workers:
            worker.start()

    def _record(self, w, stage, **details):
        if self._events is not None:
            if len(self._events) == self._events.maxlen:
                self.dropped_events += 1
            self._events.append(dict(host_ns=monotonic_ns(), batch=w.batch,
                                     layer=w.layer, version=w.version, epoch=w.epoch,
                                     stage=stage, **details))

    def drain_events(self):
        """Host timeline only. Check dropped_events before treating it as complete."""
        with self._cv:
            if self._events is None:
                return ()
            result = tuple(self._events)
            self._events.clear()
            return result

    def _wake(self):
        self._revision += 1
        self._cv.notify_all()

    def on_input(self, batch, layer, version, snapshot):
        """Open the current window; layer 47 has no next-layer prediction."""
        if (type(batch) not in (str, int) or batch == "" or type(layer) is not int
                or not 0 <= layer <= 47 or type(version) is not int or version < 0):
            raise ValueError("invalid batch, layer or weight version")
        with self._cv:
            if self._closed or self._fault or self._active is not None:
                raise RuntimeError(self._fault or "manager closed or previous dispatch missing")
            self._epoch += 1
            w = Window(str(batch), layer, version, self._epoch)
            self._active = w
            state = self._states[w] = _State()
            self._record(w, "input")
            if layer == 47:
                state.prediction_done = True
            elif len(self._requests) == self._requests.maxlen:
                state.error = "prediction backpressure"
                self._record(w, "prediction_skipped", reason=state.error)
            else:
                self._requests.append((w, snapshot))
            self._wake()
            return w

    def _predict(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._closed or self._requests)
                if self._closed:
                    return
                w, snapshot = self._requests.popleft()
                self._record(w, "prediction_start")
            try:
                result = _menu(self.predict(snapshot), w.layer + 1)
                error = None
            except Exception as exc:
                result, error = (), f"{type(exc).__name__}: {exc}"
            finally:
                del snapshot
            with self._cv:
                state = self._states.get(w)
                if state is not None:
                    state.prediction_done = True
                    if error:
                        state.error = error
                if self._active != w:
                    self._record(w, "prediction_late", error=error)
                    continue
                state.predicted = tuple(sorted(result, key=lambda c: (-c.rows, c.destination, c.expert)))
                self._record(w, "prediction_result", count=len(result), error=error)
                self._wake()

    def _current(self, w, expected):
        if self._active != w or self._states[w].phase != expected:
            raise RuntimeError(f"not the active {expected} window")
        return self._states[w]

    def on_gate(self, w):
        """Top-8 is available; hold new predictions while counts aggregate."""
        with self._cv:
            self._current(w, "predict").phase = "aggregate"
            self._record(w, "gate")
            self._wake()

    def on_hotspots(self, w, native):
        """Offer current-layer cold copies, even if prediction is still running."""
        values = _menu(native, w.layer)
        with self._cv:
            state = self._current(w, "aggregate")
            state.phase = "compete"
            state.native = values
            self._record(w, "hotspots", count=len(values))
            self._wake()

    def on_dispatch(self, w):
        """Freeze the send set; unaccepted native routes still need owner fallback."""
        with self._cv:
            if self._active != w:
                raise RuntimeError("dispatch on inactive window")
            state = self._states[w]
            state.phase = "closed"
            self._active = None
            # When forward overtakes prediction, do not let a queued stale
            # snapshot take the next window's slot. Already running jobs drain.
            if self._requests and self._requests[0][0] == w:
                self._requests.popleft()
                self._record(w, "prediction_skipped", reason="dispatch_before_start")
            self._record(w, "dispatch", unsent_native=len(state.native),
                         unsent_predicted=len(state.predicted))
            self._wake()
            return self._view(state)

    def notify_capacity(self):
        """A fresh transport-capacity signal allows one pending decision to retry."""
        with self._cv:
            self._wake()

    def _eligible(self, candidates):
        return tuple(c for c in candidates
                     if not any(c.conflicts(t.candidate) for t in self._held))

    def _arbitrate(self):
        seen = -1
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._closed or self._revision != seen)
                if self._closed:
                    return
                seen = self._revision
                w = self._active
                if w is None or self._fault or len(self._inflight) >= self.max_inflight:
                    continue
                state = self._states[w]
                if state.phase == "aggregate" or len(state.submitted) >= self.max_per_window:
                    continue
                native = self._eligible(state.native)
                predicted = self._eligible(state.predicted)
                if not native and not predicted:
                    continue
                if self._events is not None:
                    self._record(w, "menu", native=[c.key for c in native],
                                 predicted=[c.key for c in predicted],
                                 inflight=sorted(t.seq for t in self._inflight))
            # The forward thread can publish Gate or Dispatch while scoring.
            try:
                reason = "native" if native else "predicted"
                if native and predicted and self.choose:
                    selected = self.choose(native, predicted)
                    reason = "competition"
                else:
                    selected = (native or predicted)[0]
                    if native and predicted:
                        reason = "native_fallback_no_policy"
                if selected is not None and selected not in native + predicted:
                    raise ValueError("winner is not in the eligible menu")
                error = None
            except Exception as exc:
                selected, error = None, f"{type(exc).__name__}: {exc}"
            with self._cv:
                if self._revision != seen:
                    self._record(w, "decision_superseded")
                    continue
                if selected is None:
                    if error:
                        state.error = error
                    self._record(w, "defer", error=error)
                    continue
                kind = "native" if selected in native else "predicted"
                ticket = Ticket(w, self._seq, kind, selected)
                try:
                    accepted = self.try_submit(ticket)
                    if type(accepted) is not bool:
                        raise TypeError("admission must return bool")
                except Exception as exc:
                    self._fault = state.error = f"ambiguous submission: {exc}"
                    self._record(w, "transport_fault", error=self._fault,
                                 seq=ticket.seq, candidate=selected.key)
                    continue
                self._record(w, "accepted" if accepted else "no_capacity", seq=ticket.seq,
                             kind=kind, candidate=selected.key, reason=reason)
                if not accepted:
                    continue
                self._seq += 1
                state.submitted.append(ticket)
                self._inflight.add(ticket)
                self._held.add(ticket)
                if kind == "native":
                    state.native = tuple(c for c in state.native if c != selected)
                else:
                    state.predicted = tuple(c for c in state.predicted if c != selected)
                self._wake()

    def on_ready(self, ticket):
        """Call only after actual device completion; never on mere enqueue."""
        with self._cv:
            if ticket not in self._inflight:
                raise ValueError("unknown or duplicate completion")
            self._inflight.remove(ticket)
            state = self._states[ticket.window]
            state.ready.append(ticket)
            self._record(ticket.window, "ready", seq=ticket.seq)
            if state.retired:
                self._held.remove(ticket)
                if len(state.ready) == len(state.submitted):
                    del self._states[ticket.window]
            self._wake()

    def _view(self, state):
        return Observation(tuple(state.submitted), tuple(state.ready),
                           tuple(t for t in state.submitted if t in self._inflight),
                           state.native, state.predicted, state.phase,
                           state.prediction_done, state.error)

    def observe(self, w):
        """Atomic host view. Ready does not imply selected or consumed."""
        with self._cv:
            return self._view(self._states[w])

    def retire(self, w):
        """After last consumer, release ready pins; pending writes drain asynchronously."""
        with self._cv:
            state = self._states[w]
            if state.phase != "closed" or state.retired:
                raise RuntimeError("retire once after dispatch and final use")
            state.retired = True
            self._held.difference_update(state.ready)
            if len(state.ready) == len(state.submitted):
                del self._states[w]
            self._wake()

    def close(self, *, wait=False):
        """Do not cancel submitted writes; on_ready and retire remain valid."""
        with self._cv:
            if self._active is not None:
                self.on_dispatch(self._active)
            self._closed = True
            self._requests.clear()
            self._wake()
        if wait:
            for worker in self._workers:
                worker.join()
