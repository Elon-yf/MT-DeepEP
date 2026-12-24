"""A receiver-owned speculative lane, independent of the native EP2 collective.

Only the compulsory real histogram exchange carries readiness information.
No droppable predictor calls a collective or participates in the native P2P
schedule. One speculative transfer per destination can be outstanding. The
trial uses local, unpadded rows as the provisional priority, real wins ties.
"""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from queue import SimpleQueue
from threading import Lock, BoundedSemaphore, Thread, _register_atexit, get_ident
from time import monotonic_ns, sleep
from weakref import WeakSet, finalize

LIMIT = 2


_workers = WeakSet()


def _drain_workers():
    # As in concurrent.futures, drain before Python joins non-daemon threads.
    # A prediction accepted just before exit can still wake its sender.
    for worker in sorted(list(_workers), key=lambda w: w.sender):
        worker.shutdown()


_register_atexit(_drain_workers)


class _SerialWorker:
    """Start once at bind; never enter ThreadPoolExecutor.submit on forward.

    Sidecar mailboxes bound the wakeups; the accuracy arm has a separate
    snapshot budget. An idle consumer must not retain a snapshot or Sidecar.
    """
    def __init__(self, name, *, sender=False):
        self.sender = sender
        self._queue = SimpleQueue()
        self._lock = Lock()
        self._thread = Thread(name=name, target=self._consume, args=(self._queue,), daemon=False)
        self._stop = finalize(self, self._queue.put, None)
        self._thread.start()
        _workers.add(self)

    @staticmethod
    def _consume(queue):
        while True:
            job = queue.get()
            if job is None:
                return
            future, fn, args = job
            try:
                if future.set_running_or_notify_cancel():
                    try:
                        result = fn(*args)
                    except BaseException as exc:
                        future.set_exception(exc)
                    else:
                        future.set_result(result)
                        del result
            finally:
                del job, future, fn, args

    def submit(self, fn, *args):
        future = Future()
        with self._lock:
            if not self._stop.alive:
                raise RuntimeError("submission after shutdown")
            self._queue.put((future, fn, args))
        return future

    def shutdown(self, wait=True):
        with self._lock:
            self._stop()
        if wait:
            self._thread.join()


@dataclass
class Flight:
    key: str
    candidate: object
    generation: int
    ready: object
    start: object
    size: int
    submitted_ns: int
    returned_ns: int
    phase: str
    admitted_ns: int


@dataclass
class Window:
    batch: str
    layer: int
    generation: int
    trace: object
    phase: str = "early"
    prediction: object = None
    pending: tuple = ()
    flights: list = field(default_factory=list)
    future: object = None
    continuation: list = field(default_factory=list)
    gate_ns: int = 0
    cutoff_ns: int = 0
    error: str = ""
    claimed_early: tuple = ()
    ballot: dict | None = None
    scratch_waits: list | None = None
    sender_waits: list | None = None
    # Only detailed B/C/D measure queue lifetime. Never mix these host
    # observations with the stream events recorded for capture and compute.
    enqueued_ns: int | None = None
    claimed_ns: int | None = None
    returned_ns: int | None = None
    # The two CPython dict operations pop/clear serialize the final, revocable
    # handoff with Gate/Dispatch. No forward waits on a driver call or lock.
    permits: dict = field(default_factory=lambda: {("early", s): True for s in range(LIMIT)})


def decide(native, pending):
    """Return the next priority only. Never cancel an accepted send."""
    if not pending:
        return "native" if native else "idle"
    if not native or pending[0].rows > max(x[2] for x in native):
        return "predicted"
    return "native"


def native_menu(rt, update):
    if update is None:
        return ()
    placement = rt.last_placement
    rows = {(d, e): placement["assigned"][d][64 + j]
            for d, row in enumerate(placement["requested"]) for j, e in enumerate(row) if e >= 0}
    return tuple((d, e, int(rows[d, e])) for d, _, e in update.transfers if d == rt.rank)


def split_transfers(update, ready):
    """Both peers use the same observation, even when only one made a pull."""
    keep, reuse = [], []
    for dst, slot, expert in update.transfers:
        if dst not in (0, 1) or not 64 <= slot < 80 or expert // 64 != 1 - dst:
            raise RuntimeError("unexpected EP2 transfer")
        (reuse if expert in ready[dst] else keep).append((dst, slot, expert))
    return replace(update, transfers=tuple(keep)), tuple(reuse)


class Landing:
    """Immutable peer home → isolated scratch. No published slot until demand."""
    def __init__(self, runtime, group, stream, storage):
        from probeep_runtime.musa_weight_ipc import ImmutableWeightIPC
        self.rt, self.stream, self.bank = runtime, stream, storage
        self.ipc = ImmutableWeightIPC(
            (runtime.home_weights,), (self.bank,), 64, group, ranks_per_server=2,
            # Both ranks have the same two visible devices. Export a view
            # of each immutable home bank once, not 64 copies or slice
            # handles requiring the optional deep_ep.peer_weights module.
            destination_stream_copies=True, open_sources=(1 - runtime.rank,))
        self.fence = [None] * LIMIT

    def pull(self, w, c, phase):
        import torch
        rt, slot = self.rt, c.slot - 64
        if w.phase != phase or (phase, slot) not in w.permits:
            return None
        if not 0 <= slot < LIMIT:
            raise RuntimeError("invalid speculative slot")
        old = self.fence[slot]
        # A same-stream promotion normally precedes the next prediction.
        # An independent reader is not in flight on the network: unlike
        # last.ready, its wait must not survive revocation and stall later
        # layers. Yield the sender between checks, never poll on forward.
        if old is not None and not old.query():
            if w.trace:
                wait_start = monotonic_ns()
            while w.phase == phase and (phase, slot) in w.permits and not old.query():
                sleep(0)
            revoked = w.phase != phase or (phase, slot) not in w.permits
            if w.trace:
                if w.scratch_waits is None:
                    w.scratch_waits = []
                w.scratch_waits.append(dict(phase=phase, slot=c.slot, expert=c.expert,
                                            host_start_ns=wait_start, host_end_ns=monotonic_ns(),
                                            revoked=revoked))
            if revoked:
                return None
        if (c.destination != rt.rank or c.layer != w.layer + 1 or c.layer != rt.diagnostic_layer
                or c.generation != w.generation
                or rt.cache.generation != w.generation or c.expert // 64 != 1 - rt.rank
                or self.fence[slot] is not old or rt.cache.weight_version not in (0, None)):
            # A delayed worker can resume after Dispatch and cache rotation.
            if w.phase != phase or (phase, slot) not in w.permits:
                return None
            raise RuntimeError("stale or invalid speculative transfer")
        with torch.inference_mode(), torch.musa.device(rt.device), torch.musa.stream(self.stream):
            start = torch.musa.Event(enable_timing=True)
            ready = torch.musa.Event(enable_timing=True)
            self.stream.wait_event(w.prediction.candidate_ready)
            # Admission is irrevocable. The event brackets the IPC call on
            # the destination stream; it is not an observed DMA start.
            claim = monotonic_ns()
            if not w.permits.pop((phase, slot), False):
                return None
            start.record(self.stream)
            begin = monotonic_ns()
            size = self.ipc.copy_local(((rt.rank, c.slot, c.expert),))
            end = monotonic_ns()
            ready.record(self.stream)
            self.fence[slot] = ready
            if size != sum(t[slot].numel() * t.element_size() for t in self.bank):
                raise RuntimeError("incomplete peer copy")
        return Flight(f"{w.batch}:r{rt.rank}:L{w.layer}:s{slot}", c, w.generation,
                      ready, start, size, begin, end, phase, claim)

    def promote(self, flight, slot):
        import torch
        rt = self.rt
        index = flight.candidate.slot - 64
        if (flight.generation != rt.cache.generation or not flight.ready.query()
                or self.fence[index] is not flight.ready or not 64 <= slot < rt.slots):
            raise RuntimeError("promotion of stale, outstanding or replaced scratch")
        # New consumers are on the native forward stream. Only the completed
        # scratch is used; never introduce a wait for an unfinished prediction.
        for bank, live in zip(self.bank, rt.weights, strict=True):
            live[slot].copy_(bank[index], non_blocking=True)
        done = torch.musa.Event()
        done.record(rt.stream)
        self.fence[index] = done

class Sidecar:
    """One per EP rank, shared by all 48 layers. Source data is never borrowed."""
    def __init__(self, arm, learned, runtimes, landings):
        if arm not in ("accuracy", "B", "C", "D") or len(runtimes) != 48:
            raise ValueError("wrong sidecar contract")
        self.arm, self.learned, self.rts, self.landing = arm, learned, runtimes, landings
        self._owner = get_ident()
        self._stopped = False
        self.pool = _SerialWorker("learned-ep2")
        self.sender = _SerialWorker("peer-completion", sender=True)
        # Batch.feature admits a layer only after the preceding Dispatch.
        # One active driver call and ONE replaceable waiting window suffice.
        # The mailbox lock is never held for prediction, IPC or device waits.
        self._mailbox = Lock()
        self._queued = None
        self._queued_task = None
        # A queued work item owns its arguments even after
        # cancellation. Queue only a wakeup, never a tensor, in B/C/D.
        self._prediction_lock = Lock()
        self._prediction_job = None
        self._prediction_task = None
        self.budget = BoundedSemaphore(48 if arm == "accuracy" else 2)
        self.lane = Lock()
        self.last = None
        self.fault = None

    def drain_local(self):
        """One-shot, on the scheduler thread AFTER ingress and forward stop.

        Keep both ranks and their banks alive. This is neither a peer
        acknowledgement nor permission to close imports or free exports.
        Never invoke this from forward or interpreter shutdown.
        """
        import torch
        if self._stopped or get_ident() != self._owner:
            raise RuntimeError("invalid sidecar drain owner or repeated drain")
        device, rank = self.learned.device, self.learned.rank
        if (device.type != "musa" or rank not in (0, 1) or device.index != rank
                or torch.musa.current_device() != rank
                or any(rt.device != device or rt.rank != rank for rt in self.rts)):
            raise RuntimeError("sidecar drain device or rank mismatch")
        self._stopped = True
        self.pool.shutdown()
        self.sender.shutdown()
        # A pull can fail mid-copy before returning a Flight. Cover that
        # work, pending Learned operations and native promotion readers too.
        with torch.musa.device(device):
            torch.musa.synchronize()
            if self.fault is not None:
                raise RuntimeError("sidecar failed during service") from self.fault
            if (self._queued is not None or self._queued_task is not None
                    or self._prediction_job is not None or self._prediction_task is not None
                    or (self.last is not None and not self.last.ready.query())
                    or any(e is not None and not e.query()
                           for bank in self.landing.values() for e in bank.fence)):
                raise RuntimeError("incomplete local sidecar drain")
        return dict(local_device_drained=True, rank=rank, arm=self.arm,
                    last_transfer=None if self.last is None else self.last.key)

    def begin(self, batch, i, rows, trace):
        if self._stopped:
            raise RuntimeError("prediction after sidecar drain")
        if self.fault:
            raise RuntimeError("sidecar transport quarantined") from self.fault
        generation = self.rts[i+1].cache.generation if i < 47 else -1
        w = Window(batch, i, generation, trace)
        if i == 47:
            return w
        if not self.budget.acquire(False):
            w.error = "backpressure"
            return w
        try:
            if trace:
                trace.mark(i, "snapshot_start")
            snap = self.learned.capture(i, rows)
            if trace:
                trace.mark(i, "snapshot_end", event=snap.ready)
            if self.arm == "accuracy":
                w.future = self.pool.submit(self._run, w, snap)
            else:
                with self._prediction_lock:
                    if self._prediction_job is not None:
                        raise RuntimeError("overlapping prediction windows")
                    if self._prediction_task is None:
                        self._prediction_task = self.pool.submit(self._take_prediction)
                    if trace:
                        w.enqueued_ns = monotonic_ns()
                    self._prediction_job = (w, snap)
                    w.future = self._prediction_task
        except BaseException:
            self.budget.release()
            raise
        return w

    def _take_prediction(self):
        # Claim and expiry are mutually exclusive. Drop the lock before
        # invoking Learned or interacting with the device or sender.
        with self._prediction_lock:
            job = self._prediction_job
            if job is not None and job[0].trace:
                job[0].claimed_ns = monotonic_ns()
            self._prediction_job = self._prediction_task = None
        if job is not None:
            self._run(*job)

    def _run(self, w, snap):
        try:
            if w.phase == "closed" and self.arm != "accuracy":
                w.error = "expired"
                return
            result = self.learned.predict(snap)
            if w.trace:
                w.returned_ns = monotonic_ns()
            w.prediction = result
            target = self.rts[w.layer + 1]
            bank = target.cache
            w.pending = tuple(replace(c, generation=w.generation) for c in result.candidates
                              if bank.weight_version != 0 or c.expert not in bank.residents[target.rank])
            # Even the first driver call can stall. It must not occupy
            # the Learned worker when the next layer's input arrives.
            self._wake(w)
        except BaseException as exc:
            self.fault = exc
            w.error = type(exc).__name__ + ": " + str(exc)
            raise
        finally:
            self.budget.release()

    def _wake(self, w):
        if self.arm not in ("C", "D") or not w.pending:
            return
        ticket = None
        with self._mailbox:
            # Coalesce changes of turn while queued. A stale wake cannot
            # overwrite a newer layer, even if Learned was descheduled.
            if w.phase not in ("early", "winner", "open") or self._queued is w:
                return
            if self._queued is None:
                # Publish a single replaceable wake before entering the
                # sender. The model must still be able to reopen or close
                # this window while the prediction worker is submitting.
                ticket = self._queued_task = Future()
            elif self._queued.phase != "closed":
                raise RuntimeError("overlapping speculative send windows")
            self._queued = w
            w.continuation.append(self._queued_task)
        if ticket is None:
            return
        try:
            self.sender.submit(self._send_next, ticket)
        except BaseException as exc:
            with self._mailbox:
                self.fault = exc
                if self._queued_task is ticket:
                    self._queued = self._queued_task = None
                else:
                    # A worker claimed this ticket before submit failed.
                    raise
            ticket.set_exception(exc)
            raise

    def _send_next(self, ticket):
        with self._mailbox:
            if self._queued_task is not ticket:
                return
            w = self._queued
            self._queued = self._queued_task = None
        try:
            if self.fault:
                raise RuntimeError("sidecar transport quarantined") from self.fault
            self._continue(w)
        except BaseException as exc:
            if self.fault is None:
                self.fault = exc
            ticket.set_exception(exc)
        else:
            ticket.set_result(None)

    def _continue(self, w):
        try:
            while w.phase in ("early", "winner", "open") and w.pending:
                prior = self.last
                if prior is not None and not prior.ready.query():
                    # Only this completion worker waits. The forward thread
                    # and Learned worker can both advance to the next layer.
                    if w.trace:
                        candidate = w.pending[0]
                        begin = monotonic_ns()
                    prior.ready.synchronize()
                    if w.trace:
                        end = monotonic_ns()
                        if w.sender_waits is None:
                            w.sender_waits = []
                        w.sender_waits.append(dict(prior_id=prior.key, slot=candidate.slot,
                                                   expert=candidate.expert, host_start_ns=begin,
                                                   host_end_ns=end))
                phase = w.phase
                if phase not in ("early", "winner", "open") or not self._try_one(w, phase):
                    return
        except Exception as exc:
            self.fault = exc
            w.error = type(exc).__name__ + ": " + str(exc)
            raise

    def _try_one(self, w, phase):
        if not self.lane.acquire(False):
            return False
        try:
            if (w.phase != phase or not w.pending or
                    self.last is not None and not self.last.ready.query()):
                return False
            first = w.pending[0]
            flight = self.landing[first.layer].pull(w, first, phase)
            if flight is None:
                return False
            self.last = flight
            w.flights.append(flight)
            w.pending = w.pending[1:]
            return True
        finally:
            self.lane.release()

    @staticmethod
    def gate(w):
        if w.phase != "early":
            raise RuntimeError("duplicate or late Gate")
        # The worker removes its permit immediately before entering the
        # driver. A missing permit is irrevocable, even if no Flight exists
        # yet. Do not read-then-clear: that can miss a concurrent claim.
        w.claimed_early = tuple(64 + s for s in range(LIMIT)
                                if not w.permits.pop(("early", s), False))
        w.phase = "aggregate"
        w.gate_ns = monotonic_ns()

    def compete(self, w, rt, update):
        if w.phase != "aggregate" or rt.diagnostic_layer != w.layer:
            raise RuntimeError("unqualified send window")
        if self.fault:
            raise RuntimeError("sidecar failure") from self.fault
        trace = w.trace
        if trace:
            trace.mark(w.layer, "competition_start")
        begin = monotonic_ns()
        native = native_menu(rt, update)
        pending = tuple(c for c in w.pending if c.slot not in w.claimed_early)
        priority = decide(native, pending)
        if trace:
            flights = tuple(w.flights)
            submitting = [s for s in w.claimed_early
                          if not any(f.candidate.slot == s for f in flights)]
            in_flight = [f.key for f in flights if not f.ready.query()]
        if (priority == "predicted" and self.arm in ("C", "D")
                and update is not None and update.transfers):
            # A win authorizes only this head on the peer worker. Never
            # enter the IPC driver or wait for that worker on the model path.
            w.permits[("winner", pending[0].slot - 64)] = True
            w.phase = "winner"
            self._wake(w)
        else:
            w.phase = "native"
        if update is None or not update.transfers:
            self.native_submitted(w)
        if trace:
            trace.mark(w.layer, "competition_end")
            w.ballot = dict(stage="competition", native=native, pending=[c.key for c in pending],
                            priority=priority, in_flight=in_flight, submitting_slots=submitting,
                            host_start_ns=begin, host_end_ns=monotonic_ns(),
                            policy="destination_rows_real_ties", gate_host_ns=w.gate_ns)
        return update

    def native_submitted(self, w):
        # Previously busy predictions remain revocable after the native
        # batch has taken its turn. Recheck an idle lane until Dispatch.
        if w.phase not in ("native", "winner"):
            raise RuntimeError("native transfer outside its send turn")
        if self.arm in ("C", "D") and w.layer < 47:
            # Drop an unclaimed priority permit. It may still be sent as
            # open, but never report that as a winning submission.
            w.permits.clear()
            w.permits.update({("open", s): True for s in range(LIMIT)})
            w.phase = "open"
            self._wake(w)

    def dispatch(self, w):
        if w.phase not in ("native", "open"):
            raise RuntimeError("missing send decision")
        self._close(w)

    def abort(self, windows):
        # A claimed IPC may still publish its Flight. Never cancel it or
        # join a worker here. Revoke the current unclaimed permits first.
        for w in reversed(windows):
            if w.phase != "closed":
                self._close(w)
        if self.fault is None:
            # Do not keep the entire failed forward traceback alive.
            self.fault = RuntimeError("aborted EP2 forward")

    def _close(self, w):
        w.permits.clear()
        w.phase = "closed"
        w.cutoff_ns = monotonic_ns()
        if self.arm != "accuracy" and w.future is not None:
            with self._prediction_lock:
                queued = self._prediction_job
                if queued is None or queued[0] is not w:
                    return  # Already claimed; only _run releases its budget.
                self._prediction_job = None
                # Leave the bounded wakeup available to the next layer.
                w.future = None
                w.error = "expired"
            self.budget.release()

    def published(self, previous, rt, batch):
        if previous is None:
            return {}
        if (previous.batch != batch or previous.layer + 1 != rt.diagnostic_layer
                or previous.phase != "closed" or previous.generation != rt.cache.generation):
            raise RuntimeError("invalid prediction lineage")
        # Capture exactly the tickets used for the histogram announcement.
        # A second query during diagnostics could see different completions.
        trace = previous.trace
        if trace:
            begin = monotonic_ns()
        observed = tuple(previous.flights)
        local = {f.candidate.expert: f for f in observed
                 if f.candidate.destination == rt.rank and f.ready.query()}
        if trace:
            end = monotonic_ns()
            trace.decision(rt.diagnostic_layer, stage="readiness_snapshot",
                           source_layer=previous.layer, host_start_ns=begin, host_end_ns=end,
                           observed=[f.key for f in observed if f.candidate.destination == rt.rank],
                           ready=[f.key for f in local.values()])
        return local

    def adopt(self, w, rt, update, shared, local):
        if update is None or self.arm != "D":
            return update
        if update.generation != rt.cache.generation or update.weight_version != 0:
            raise RuntimeError("stale real demand")
        changed, reuse = split_transfers(update, shared)
        for dst, slot, expert in reuse:
            if dst != rt.rank:
                continue
            f = local[expert]
            self.landing[w.layer].promote(f, slot)
            if w.trace:
                w.trace.decision(w.layer, stage="promote", transfer_id=f.key,
                                 expert=expert, destination=dst, slot=slot)
        return changed

    @staticmethod
    def seal(w):
        # Diagnostic/accuracy runs only. Never called in a light TTFT run.
        if w.future:
            w.future.result()
        for continuation in w.continuation:
            continuation.result()
        trace = w.trace
        if trace:
            i = w.layer
            result = w.prediction
            if w.ballot is not None:
                # Only a returned ticket proves submission. This resolution
                # happens after the diagnostic forward, not at ballot time.
                trace.decision(i, **w.ballot, submitted=any(f.phase == "winner" for f in w.flights))
            # Resolved after the forward and sender continuations, not the
            # possibly shorter readiness prefix observed by the next layer.
            trace.decision(i, stage="cutoff", host_ns=w.cutoff_ns, prediction_error=w.error,
                           final_ticket_ids=[f.key for f in w.flights],
                           scratch_waits=w.scratch_waits or [], sender_waits=w.sender_waits or [])
            if w.enqueued_ns is not None:
                trace.decision(i, stage="prediction_queue", enqueued_ns=w.enqueued_ns,
                               claimed_ns=w.claimed_ns, returned_ns=w.returned_ns)
            if result:
                trace.mark(i, "prediction_start", event=result.start)
                trace.mark(i, "prediction_done", event=result.end)
                trace.mark(i, "prediction_ready", event=result.candidate_ready)
                trace.decision(i, stage="predicted_top8", ids=result.top8)
            for f in w.flights:
                c = f.candidate
                trace.transfer(i, f.key, "predicted", destination=c.destination, expert=c.expert,
                               slot=c.slot, logical_bytes=f.size, start=f.start, ready=f.ready,
                               host_submit_ns=f.submitted_ns, host_return_ns=f.returned_ns,
                               phase=f.phase, host_admit_ns=f.admitted_ns,
                               generation=f.generation, version=0)
