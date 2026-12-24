"""CPU-only: force two layers to overlap one accepted IPC submission."""

from pathlib import Path
import sys
from threading import Event, get_ident
from unittest.mock import patch
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_ep2_forward import Candidate, pipeline, torch
from adapter.ep2_attach import observe_with_ready


class SenderHandoff(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backlog = []

    @classmethod
    def tearDownClass(cls):
        for row in cls.backlog:
            print(row, flush=True)

    def _hold_first_prediction(self, arm, last):
        """Keep L0 computing past Dispatch; open the final window before freeing it."""
        from weakref import ref
        with pipeline(arm, False) as (b, _, __):
            m = b.m
            entered, resume = Event(), Event()
            calls, windows, tensors = [], [], []
            capture, predict = m.learned.capture, m.learned.predict

            def snapshot(i, rows):
                snap = capture(i, rows)
                m.learned.snapshots.clear()  # The fixture must not retain the owned copy.
                tensors.append(ref(snap.rows))
                return snap

            def held(snap):
                calls.append(snap.layer)
                if snap.layer == 0:
                    entered.set()
                    if not resume.wait(5):
                        raise TimeoutError("model waited for the previous prediction")
                return predict(snap)

            m.learned.capture, m.learned.predict = snapshot, held
            rows = torch.ones(1, 2048, dtype=torch.bfloat16)
            try:
                for i in range(last + 1):
                    w = m.begin(b.key, i, rows, None)
                    windows.append(w)
                    if i == 0:
                        self.assertTrue(entered.wait(2))
                    if i < last:
                        m.gate(w)
                        m.compete(w, m.rts[i], None)
                        m.dispatch(w)
                self.assertEqual(calls, [0])
                held_layers = [i for i, t in enumerate(tensors) if t() is not None]
            finally:
                resume.set()
            m.pool.submit(lambda: None).result(timeout=2)
            m.sender.submit(lambda: None).result(timeout=2)
            m.gate(w)
            m.compete(w, m.rts[last], None)
            m.dispatch(w)
            for win in windows:
                m.seal(win)
            actual = [i for i, win in enumerate(windows) if win.flights]
            self.backlog.append(
                f"prediction backlog arm={arm} last={last} calls={calls} held={held_layers} "
                f"copies={actual} expired={sum(x.error == 'expired' for x in windows)} "
                f"backpressure={sum(x.error == 'backpressure' for x in windows)}")
            self.assertIsNone(m.fault)
            self.assertEqual(calls, list(range(last + 1)) if arm == "accuracy" else [0, last])
            self.assertEqual(held_layers, calls)
            self.assertEqual(actual, [last] if arm in ("C", "D") else [])
            self.assertEqual([x.error for x in windows], [""] * (last + 1) if arm == "accuracy"
                             else [""] + ["expired"] * (last - 1) + [""])
            if actual:
                self.assertEqual([f.phase for f in w.flights], ["early"])
                self.assertEqual(m.landing[last+1].ipc.pulls, [(1, 64, 3)])

    def test_expired_prediction_cannot_displace_live_layer(self):
        for arm in "BCD":
            for last in (2, 46):
                with self.subTest(arm=arm, last=last):
                    self._hold_first_prediction(arm, last)

    def test_accuracy_keeps_all_predictions_under_backlog(self):
        self._hold_first_prediction("accuracy", 46)

    def test_same_stream_promotion_precedes_next_batch_candidate(self):
        # Model a FIFO producer stream. Completing an input event also
        # completes all earlier reads on that stream, not unrelated events.
        from adapter.ep2_predict import LearnedSide
        from types import SimpleNamespace
        with pipeline("D", False) as (b, _, __):
            m, producer = b.m, torch.musa
            old_reader, dependencies, checked = [], [], []
            marker = producer.Event

            class Ordered(marker):
                def record(self, stream):
                    super().record(stream)
                    self.owner = stream
                    if stream is producer:
                        self.done = False
                        old_reader.append(self)

                def synchronize(self):
                    raise AssertionError("unexpected host event wait")

            class PredictionStream:
                tick = 0

                def wait_event(self, event):
                    dependencies.append(event)

            class Result:
                def cpu(self):
                    dependency = dependencies.pop()
                    self_stream = dependency.owner
                    for e in old_reader:
                        if e.owner is self_stream and e.t <= dependency.t:
                            e.done = True
                    return torch.tensor([[3, 64, 65, 66, 67, 68, 69, 70]])

            side = object.__new__(LearnedSide)
            side.rank, side.limit, side._producer = 1, 1, get_ident()
            side.device, side.stream = torch.device("cpu"), PredictionStream()
            side.learned = [SimpleNamespace(predict_top8=lambda _: Result())] * 47
            rows = torch.ones(1, 2048, dtype=torch.bfloat16)
            for i in range(47):
                landing = m.landing[i + 1]
                landing.stream = type(producer)()
                w = m.begin(b.key, i, rows, None)
                w.future.result(timeout=2)
                m.sender.submit(lambda: None).result(timeout=2)
                m.gate(w)
                m.compete(w, m.rts[i], None)
                m.dispatch(w)
                first, = w.flights
                with patch.object(producer, "Event", Ordered):
                    landing.promote(first, 64)
                self.assertFalse(landing.fence[0].query())
                checked.append(landing.fence[0])

            m.learned = side
            with (patch.object(producer, "Event", Ordered),
                  patch.object(torch.Tensor, "record_stream", lambda *_: None)):
                for i, fence in enumerate(checked):
                    w = m.begin("79:extend:1", i, rows, None)
                    w.future.result(timeout=2)
                    self.assertTrue(fence.query())
                    m.sender.submit(lambda: None).result(timeout=2)
                    self.assertEqual([t.phase for t in w.flights], ["early"])
                    m.gate(w)
                    m.compete(w, m.rts[i], None)
                    m.dispatch(w)
            self.assertEqual(len(checked), 47)
            self.assertFalse(dependencies)
            self.assertIsNone(m.fault)

    def test_closed_reader_cannot_block_an_independent_landing(self):
        # Counterfactual: a previous reader remains busy even after this
        # window expires. It is NOT an accepted network transfer.
        with pipeline("D", False) as (b, _, __):
            m = b.m
            queried, release, next_sent = Event(), Event(), Event()

            class Reader:
                def query(self):
                    queried.set()
                    return release.is_set()

                def synchronize(self):
                    if not release.wait(5):
                        raise TimeoutError("reader remained blocked")

            m.landing[1].fence[0] = Reader()
            copy = m.landing[2].ipc.copy_local

            def observed(items):
                size = copy(items)
                next_sent.set()
                return size

            m.landing[2].ipc.copy_local = observed
            rows = torch.zeros(1, 2048, dtype=torch.bfloat16)
            try:
                old = m.begin(b.key, 0, rows, None)
                old.future.result(timeout=2)
                self.assertTrue(queried.wait(2))
                m.gate(old)
                m.compete(old, m.rts[0], None)
                m.dispatch(old)
                current = m.begin(b.key, 1, rows, None)
                current.future.result(timeout=2)
                self.assertTrue(next_sent.wait(2), "expired L0 reader blocked independent L1 send")
                self.assertFalse(release.is_set())
            finally:
                release.set()
            m.sender.submit(lambda: None).result(timeout=2)
            self.assertEqual((old.claimed_early, old.flights, m.landing[1].ipc.pulls), ((), [], []))
            self.assertIsNone(old.scratch_waits)  # Light forward collects no wait trace.
            self.assertEqual([t.phase for t in current.flights], ["early"])
            self.assertEqual(m.landing[2].ipc.pulls, [(1, 64, 3)])
            m.gate(current)
            m.compete(current, m.rts[1], None)
            m.dispatch(current)
            self.assertIsNone(m.fault)

    def test_scratch_release_rechecks_turn_without_waiting_on_forward(self):
        # The previous batch is still reading the private slot on its model
        # stream. There is no prior network transfer to wake this sender.
        for stage in ("early", "vote", "winner", "open", "closed"):
            with self.subTest(stage=stage), pipeline("D", True) as (b, _, __):
                m, owner = b.m, get_ident()
                landing, rt = m.landing[1], m.rts[0]
                examined, release = Event(), Event()
                calls = []
                copy = landing.ipc.copy_local

                class Reader:
                    def query(self):
                        done = release.is_set()
                        examined.set()
                        return done

                    def synchronize(self):
                        if get_ident() == owner or not release.wait(4):
                            raise AssertionError("model waited for scratch reuse")

                def guarded(items):
                    self.assertTrue(release.is_set())
                    self.assertNotEqual(get_ident(), owner)
                    calls.append(items)
                    return copy(items)

                landing.ipc.copy_local = guarded
                landing.fence[0] = Reader()
                if stage == "winner":
                    predict = m.learned.predict

                    def predict_two(snap):
                        result = predict(snap)
                        result.candidates = (Candidate(1, 1, 64, 3, rows=2),)
                        return result

                    m.learned.predict = predict_two

                def submit_native():
                    rt.mod.transfer_ops(update.transfers, rt.weights, rt.rank, rt.metadata, rt.home)
                    m.native_submitted(w)

                try:
                    w = m.begin(b.key, 0, torch.zeros(2 if stage == "winner" else 1, 2048), b.trace)
                    w.future.result(timeout=2)
                    self.assertTrue(examined.wait(2))
                    self.assertFalse(calls)
                    if stage != "early":
                        m.gate(w)
                        update = rt.prepare_placement(0)
                        m.compete(w, rt, update)
                        self.assertEqual(w.ballot["priority"], "predicted" if stage == "winner" else "native")
                        if stage in ("open", "closed"):
                            submit_native()
                        if stage == "closed":
                            m.dispatch(w)
                    # The prediction worker must still be free for another job.
                    self.assertTrue(m.pool.submit(lambda: True).result(timeout=2))
                finally:
                    release.set()
                m.sender.submit(lambda: None).result(timeout=2)
                self.assertIsNone(m.fault)
                expected = [stage] if stage in ("early", "open", "winner") else []
                self.assertEqual([f.phase for f in w.flights], expected)
                self.assertEqual(len(calls), len(expected))
                if stage == "early":
                    m.gate(w)
                    self.assertEqual(w.claimed_early, (64,))
                    m.compete(w, rt, None)
                if stage in ("vote", "winner"):
                    submit_native()
                if stage != "closed":
                    m.dispatch(w)
                m.seal(w)
                cutoff, = (d for d in b.trace._rows[0]["decisions"] if d["stage"] == "cutoff")
                early = cutoff["scratch_waits"][0]
                self.assertEqual((early["phase"], early["slot"], early["expert"]), ("early", 64, 3))
                self.assertEqual(early["revoked"], stage != "early")
                self.assertLessEqual(early["host_start_ns"], early["host_end_ns"])
                self.assertIsNone(m.fault)

    def test_copy_start_marker_requires_claim(self):
        from adapter.ep2_sidecar import Window
        for close in (True, False):
            with self.subTest(close=close), pipeline("D", True) as (b, _, __):
                m, marks = b.m, []
                w = Window(b.key, 0, m.rts[1].cache.generation, b.trace)
                w.prediction = m.learned.predict(m.learned.capture(0, torch.zeros(1, 2048)))
                landing = m.landing[1]
                original = torch.musa.Event

                class Marker(original):
                    def record(self, stream):
                        marks.append((("early", 0) in w.permits, len(landing.ipc.pulls)))
                        super().record(stream)

                with patch.object(torch.musa, "Event", Marker), patch.object(
                        landing.stream, "wait_event", lambda _: m.gate(w) if close else None):
                    f = m.sender.submit(landing.pull, w, w.prediction.candidates[0], "early").result(timeout=2)
                self.assertEqual(f is None, close)
                self.assertEqual(marks, [] if close else [(False, 0), (False, 1)])

    def test_route_snapshot_cannot_extend_early_send(self):
        # Release the predictor while the observer is cloning Top-8. The
        # real route is already available; the new item must face the native
        # one-row request, which wins the tie. Only the fixture waits.
        for arm in "CD":
            with self.subTest(arm=arm), pipeline(arm, True) as (b, layers, mod):
                m, trace = b.m, b.trace
                release, observed = Event(), []
                predict, mark = m.learned.predict, trace.mark

                def delayed(snap):
                    if snap.layer == 0 and not release.wait(5):
                        raise TimeoutError("missing route observer")
                    return predict(snap)

                def at_snapshot(i, name, **kwargs):
                    event = mark(i, name, **kwargs)
                    if i == 0 and name == "route_snapshot_start":
                        w = b.windows[0]
                        release.set()
                        w.future.result(timeout=2)
                        m.sender.submit(lambda: None).result(timeout=2)
                        observed.append((w.phase, list(m.landing[1].ipc.pulls)))
                    return event

                m.learned.predict, trace.mark = delayed, at_snapshot
                try:
                    with b.capture(layers, mod):
                        for i, layer in enumerate(layers):
                            layer(b, m.rts[i], i != 0)
                finally:
                    release.set()
                w = b.windows[0]
                m.seal(w)
                self.assertEqual(observed, [("aggregate", [])])
                self.assertEqual(w.claimed_early, ())
                self.assertEqual(w.ballot["priority"], "native")
                self.assertEqual([key[3] for key in w.ballot["pending"]], [3])
                self.assertTrue(all(f.phase == "open" for f in w.flights))
                self.assertEqual(trace._routes[0][0].tolist(), m.rts[0].selected.tolist())
                self.assertTrue(all(x.phase == "closed" for x in b.windows.values()))

    def test_sender_submission_does_not_block_dispatch(self):
        # Stop Learned inside executor submission, *before* the IPC worker
        # starts. The forward must close this window and offer the next one.
        from concurrent.futures import ThreadPoolExecutor
        for arm in "CD":
            with self.subTest(arm=arm), pipeline(arm, False) as (batch, _, __):
                m = batch.m
                entered, release = Event(), Event()
                rows = torch.zeros(4, 2048, dtype=torch.bfloat16)
                submit = m.sender.submit

                def held(*args):
                    entered.set()
                    if not release.wait(6):
                        raise TimeoutError("sender was not released")
                    return submit(*args)

                def advance(first):
                    m.gate(first)
                    m.compete(first, m.rts[0], None)
                    m.dispatch(first)
                    return m.begin(batch.key, 1, rows, None)

                with patch.object(m.sender, "submit", held), ThreadPoolExecutor(1) as forward:
                    try:
                        first = m.begin(batch.key, 0, rows, None)
                        self.assertTrue(entered.wait(2))
                        second = forward.submit(advance, first).result(timeout=2)
                        self.assertEqual(first.phase, "closed")
                        self.assertFalse(first.future.done())
                    finally:
                        release.set()
                first.future.result(timeout=2)
                second.future.result(timeout=2)
                submit(lambda: None).result(timeout=2)
                m.gate(second)
                m.compete(second, m.rts[1], None)
                m.dispatch(second)
                m.seal(first)
                m.seal(second)
                self.assertEqual(m.landing[1].ipc.pulls, [])
                self.assertEqual(m.landing[2].ipc.pulls, [(1, 64, 3)])
                self.assertEqual([f.phase for f in second.flights], ["early"])
                self.assertIsNone(m.fault)

    def test_foreground_independent_of_executor_global_lock(self):
        # A different pool may be starting a worker inside submit(). Use
        # ordinary threads for the barrier so they cannot need that same lock.
        from concurrent.futures.thread import _global_shutdown_lock
        from threading import Thread
        for arm, path in (("B", "begin"), ("C", "begin"), ("D", "begin"),
                          ("C", "open"), ("D", "open")):
            with self.subTest(arm=arm, path=path), pipeline(arm, False) as (batch, _, __):
                m = batch.m
                rows = torch.zeros(4, 2048, dtype=torch.bfloat16)
                entered, finished, timeout = Event(), Event(), Event()
                release_prediction = Event()
                predict = m.learned.predict

                def held(snap):
                    if not release_prediction.wait(4):
                        raise TimeoutError("Gate not reached")
                    return predict(snap)

                def stall():
                    with _global_shutdown_lock:
                        entered.set()
                        if not finished.wait(1):
                            timeout.set()

                if path == "open":
                    m.learned.predict = held
                    w = m.begin(batch.key, 0, rows, None)
                    m.gate(w)
                    release_prediction.set()
                    w.future.result(timeout=2)
                    self.assertFalse(w.continuation)
                blocker = Thread(target=stall)
                blocker.start()
                try:
                    self.assertTrue(entered.wait(2))
                    if path == "begin":
                        w = m.begin(batch.key, 0, rows, None)
                        m.gate(w)
                    m.compete(w, m.rts[0], None)
                    m.dispatch(w)
                finally:
                    finished.set()
                    blocker.join(2)
                self.assertFalse(timeout.is_set(), "forward waited on the executor global lock")
                self.assertEqual(w.phase, "closed")
                m.seal(w)
                self.assertIsNone(m.fault)

    def test_exit_drain_allows_last_prediction_to_send(self):
        import subprocess
        # Release the prediction only once interpreter teardown begins.
        program = """
import sys, threading
sys.path.insert(0, sys.argv[1])
from adapter.ep2_sidecar import Sidecar
m = Sidecar('D', None, [None]*48, {})
release = threading.Event()
def predict():
    if not release.wait(4):
        raise TimeoutError()
    m.sender.submit(print, 'last send')
threading._register_atexit(release.set)
m.pool.submit(predict)
"""
        proc = subprocess.run([sys.executable, "-IB", "-c", program,
                               str(Path(__file__).resolve().parents[1])],
                              timeout=8, capture_output=True, text=True)
        self.assertEqual((proc.returncode, proc.stdout, proc.stderr), (0, "last send\n", ""))

    def test_failed_forward_revokes_only_unclaimed_work(self):
        # Fail the real hook scope with work in four distinct states. Hold the
        # selected step until capture has returned, not for a fixed delay.
        for arm in "CD":
            for stage in ("queued", "predict", "reader", "copy"):
                with self.subTest(arm=arm, stage=stage), pipeline(arm, False) as (b, layers, mod):
                    m = b.m
                    entered, release = Event(), Event()
                    bank = m.landing[1]
                    predict, copy = m.learned.predict, bank.ipc.copy_local
                    calls = []

                    def hold():
                        entered.set()
                        if not release.wait(5):
                            raise TimeoutError("forward waited for speculative work")

                    def delayed(snap):
                        calls.append(snap.layer)
                        if stage == "predict":
                            hold()
                        return predict(snap)

                    class Reader:
                        def query(self):
                            entered.set()
                            return release.is_set()

                    def accepted(items):
                        hold()
                        return copy(items)

                    m.learned.predict = delayed
                    if stage == "queued":
                        m.pool.submit(hold)
                    elif stage == "reader":
                        bank.fence[0] = Reader()
                    elif stage == "copy":
                        bank.ipc.copy_local = accepted
                    failure = ValueError("failed EXTEND")
                    try:
                        with self.assertRaises((ValueError, RuntimeError)) as err:
                            with b.capture(layers, mod):
                                layers[0].input_layernorm(torch.zeros((4, 2048), dtype=torch.bfloat16))
                                self.assertTrue(entered.wait(2))
                                if stage != "reader":
                                    raise failure
                                # A short forward also fails the 48-layer check.
                        if stage == "reader":
                            self.assertIn("missing layer", str(err.exception))
                        else:
                            self.assertIs(err.exception, failure)
                        win = b.windows[0]
                        released_reader = True
                        if stage == "reader":
                            from concurrent.futures import wait
                            released_reader = bool(wait(win.continuation, timeout=1).done)
                        queued_released = m._prediction_job is None
                        if stage == "copy":
                            self.assertFalse(win.continuation[0].done())
                    finally:
                        release.set()
                    m.pool.submit(lambda: None).result(timeout=2)
                    m.sender.submit(lambda: None).result(timeout=2)
                    self.backlog.append(f"abort arm={arm} stage={stage} predictions={len(calls)} "
                          f"copies={len(bank.ipc.pulls)} reader_free={released_reader} "
                          f"queue_free={queued_released} phase={win.phase}")
                    self.assertEqual(bank.ipc.pulls, [(1, 64, 3)] if stage == "copy" else [])
                    self.assertEqual(calls, [] if stage == "queued" else [0])
                    self.assertTrue(released_reader and queued_released)
                    self.assertEqual(len(win.flights), int(stage == "copy"))
                    self.assertEqual((win.phase, win.permits), ("closed", {}))
                    self.assertTrue(m.budget.acquire(False) and m.budget.acquire(False))
                    m.budget.release()
                    m.budget.release()
                    with self.assertRaisesRegex(RuntimeError, "quarantined"):
                        m.begin("next", 0, None, None)

    def test_spawn_drain_is_not_device_confirmation(self):
        import json
        import subprocess
        probe = Path(__file__).with_name("ep2_spawn_probe.py")
        result = subprocess.run([sys.executable, "-IB", str(probe)], capture_output=True,
                                text=True, timeout=30)
        self.assertEqual((result.returncode, result.stderr), (0, ""), result.stderr)
        data = json.loads(result.stdout)
        self.backlog.append("spawn " + result.stdout.strip())
        self.assertEqual(data["start_method"], "spawn")
        for mode, code, receipt in (("normal_return", 0, True), ("direct_exit", 7, False)):
            self.assertEqual(data[mode], dict(accepted=True, process_exit=code,
                                             host_drained=receipt, device_ready=False,
                                             device_confirmed=False))

    def test_drain_callback_requires_warmed_owner(self):
        import json
        import os
        from types import SimpleNamespace as NS
        from unittest.mock import Mock
        from adapter import ep2_attach, ep2_rank

        class Runner:
            model = NS(attn_cp_size=1, model=NS(layers=[]))

            def forward_extend(self, batch):
                return "native"

        env = {"PROBEEP_EP2_" + name: val for name, val in dict(
            ARM="D", HOST="79", RUN_ID="fixture", SOURCE="live", TRACE="0",
            OUT="/out/fixture", WEIGHTS="/unused").items()}
        def launch(host):
            return json.dumps(dict(host=host, run_id="fixture", physical_cards=[2, 3]))

        env["R277AB_EP2_RANK_JSON"] = launch("79")
        tp = NS(cpu_group=object())
        modules = {"sglang.srt.distributed.parallel_state":
                   NS(get_tp_group=lambda: tp),
                   "sglang.srt.model_executor.model_runner": NS(ModelRunner=Runner)}
        side = NS(learned=NS(rank=1), drain_local=Mock(return_value=dict(rank=1, arm="D")))
        runner = Runner()
        with (pipeline("D", False), patch.dict(sys.modules, modules), patch.dict(os.environ, env),
              patch.object(torch.distributed, "get_rank", return_value=1),
              patch.object(torch.distributed, "get_world_size", return_value=2),
              patch.object(torch.distributed, "get_backend", return_value="gloo"),
              patch.object(Path, "mkdir"), patch("builtins.print"),
              patch.object(ep2_attach, "_bind", return_value=(side, None)),
              patch.object(ep2_rank, "_runtime", return_value=dict(rank=1, pid=os.getpid())) as runtime):
            native = Runner.forward_extend
            ep2_attach.install()
            drain = Runner.forward_extend._ep2_drain_local
            with self.assertRaisesRegex(RuntimeError, "matching"):
                drain(runner)
            self.assertEqual(runner.forward_extend(NS(forward_mode=NS(name="EXTEND"))), "native")
            with self.assertRaisesRegex(RuntimeError, "matching"):
                drain(Runner())
            with patch.object(os, "getpid", return_value=-1), self.assertRaisesRegex(RuntimeError, "matching"):
                drain(runner)
            with patch.dict(os.environ, R277AB_EP2_RANK_JSON=launch("83")), self.assertRaisesRegex(RuntimeError, "host"):
                drain(runner)
            runtime.assert_not_called()
            runtime.return_value = dict(rank=0)
            with self.assertRaisesRegex(RuntimeError, "rank"):
                drain(runner)
            side.drain_local.assert_not_called()
            runtime.return_value = dict(rank=1, pid=os.getpid())
            close = Runner.forward_extend._ep2_close_peer
            with patch.object(tp, "cpu_group", object()), self.assertRaisesRegex(RuntimeError, "replaced"):
                close(runner)
            changed = json.dumps(dict(host="79", run_id="fixture", physical_cards=[2, 4]))
            with patch.dict(os.environ, R277AB_EP2_RANK_JSON=changed), self.assertRaisesRegex(RuntimeError, "card"):
                close(runner)
            with patch.object(ep2_attach, "_close_ep2_peer") as stop:
                close(runner)
                stop.assert_called_once_with(side, tp.cpu_group, json.loads(launch("79")), runtime.return_value)
            self.assertEqual(drain(runner), dict(rank=1, pid=os.getpid(), arm="D"))
            side.drain_local.assert_called_once()
            Runner.forward_extend = native
            os.environ.update(PROBEEP_EP2_ARM="A", PROBEEP_EP2_TRACE="1")
            ep2_attach.install()
            self.assertFalse(hasattr(Runner.forward_extend, "_ep2_drain_local"))
            self.assertFalse(hasattr(Runner.forward_extend, "_ep2_close_peer"))

    def test_two_rank_controlled_drain(self):
        import json
        import subprocess
        probe = Path(__file__).with_name("ep2_drain_probe.py")
        result = subprocess.run([sys.executable, "-IB", str(probe)], capture_output=True,
                                text=True, timeout=35)
        self.assertEqual((result.returncode, result.stderr), (0, ""), result.stderr)
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([r["mode"] for r in rows], ["copy", "promotion", "empty", "partial",
                                                   "device_fault", "stale_reader", "lost"])
        for row in rows:
            mode, slow = row["mode"], row["slow"]
            self.backlog.append("drain " + json.dumps(row))
            local = {n: value for kind, n, value, *_ in row["events"] if kind == "local"}
            self.assertIn(1-slow, local)
            self.assertEqual(slow in local, mode in ("copy", "promotion", "empty"))
            for n, value in local.items():
                last = None if n == slow and mode == "empty" else f"r{n}:last"
                self.assertEqual(value, dict(local_device_drained=True, rank=n, arm="D",
                                             last_transfer=last))
            if mode == "partial":
                self.assertIn(["failed", slow, "sidecar failed during service", "SystemExit"],
                              row["events"])

    def test_failed_sender_submission_settles_ticket(self):
        with pipeline("D", False) as (batch, _, __):
            m = batch.m
            rows = torch.zeros(4, 2048, dtype=torch.bfloat16)
            failure = RuntimeError("sender rejected")
            with patch.object(m.sender, "submit", side_effect=failure):
                w = m.begin(batch.key, 0, rows, None)
                self.assertIs(w.future.exception(timeout=2), failure)
            ticket, = w.continuation
            self.assertIs(ticket.exception(timeout=2), failure)
            self.assertIsNone(m._queued)
            self.assertIsNone(m._queued_task)
            self.assertEqual(m.landing[1].ipc.pulls, [])
            with self.assertRaisesRegex(RuntimeError, "quarantined"):
                m.begin(batch.key, 1, rows, None)

    def test_dispatch_expires_backlog_but_keeps_last_eligible_layer(self):
        # Hold the only sender across all 47 prediction windows. Every
        # earlier window closes, then a late callback tries to wake it.
        for arm in "CD":
            with self.subTest(arm=arm), pipeline(arm, False) as (batch, _, __):
                m = batch.m
                release = Event()
                busy = m.sender.submit(release.wait, 8)
                rows = torch.zeros(4, 2048, dtype=torch.bfloat16)
                windows = []
                try:
                    for i in range(47):
                        w = m.begin(batch.key, i, rows, None)
                        windows.append(w)
                        w.future.result(timeout=2)
                        if i < 46:
                            m.gate(w)
                            m.compete(w, m.rts[i], None)
                            m.dispatch(w)
                    m._wake(windows[0])
                    self.assertFalse(any(land.ipc.pulls for land in m.landing.values()))
                finally:
                    release.set()
                self.assertTrue(busy.result(timeout=2))
                m.sender.submit(lambda: None).result(timeout=2)
                self.assertEqual([len(x.flights) for x in windows], [0]*46 + [1])
                self.assertEqual([i for i, land in m.landing.items() if land.ipc.pulls], [47])
                self.assertEqual(windows[-1].flights[0].phase, "early")
                self.assertIsNone(m.fault)

    def _overlap(self, arm, native_rows, inside_driver):
        with pipeline(arm, True) as (batch, _, __):
            manager = batch.m
            first, second = manager.landing[1], manager.landing[2]
            blocked, release, sent = Event(), Event(), Event()
            predict = manager.learned.predict

            def two_then_one(snap):
                result = predict(snap)
                if snap.layer == 0:
                    result.candidates = (Candidate(1, 1, 64, 5, rows=4),
                                         Candidate(1, 1, 65, 4, rows=2))
                return result  # L1 predicts expert 3, matching L2's native demand.

            def stall():
                blocked.set()
                if not release.wait(8):
                    raise TimeoutError("model path waited on the previous transfer")

            if inside_driver:
                copy = first.ipc.copy_local

                def held_copy(transfers):
                    stall()  # Permit claimed; the driver has not returned a ticket.
                    return copy(transfers)

                first.ipc.copy_local = held_copy
            else:
                pull = first.pull

                def held_ready(w, candidate, phase):
                    flight = pull(w, candidate, phase)
                    if candidate.slot == 64:
                        flight.ready.query = release.is_set
                        flight.ready.synchronize = stall
                    return flight

                first.pull = held_ready

            next_copy = second.ipc.copy_local

            def observe_send(transfers):
                size = next_copy(transfers)
                sent.set()
                return size

            second.ipc.copy_local = observe_send
            manager.learned.predict = two_then_one
            rows = torch.zeros(4, 2048, dtype=torch.bfloat16)
            try:
                old = manager.begin(batch.key, 0, rows, batch.trace)
                self.assertTrue(blocked.wait(2), "L0 never entered the controlled stall")
                manager.gate(old)
                rt = manager.rts[0]
                update = rt.prepare_placement(0)
                rt.last_placement["assigned"][1][64] = native_rows
                self.assertIs(manager.compete(old, rt, update), update)
                self.assertEqual(old.ballot["priority"], "predicted" if native_rows < 2 else "native")
                self.assertEqual(len(old.ballot["pending"]), 1)
                manager.native_submitted(old)
                manager.dispatch(old)
                current = manager.begin(batch.key, 1, rows, batch.trace)
                # Only the test waits. Neither the model nor the next predictor
                # should depend on the driver or the prior device event.
                current.future.result(timeout=1)
                self.assertIsNotNone(current.prediction)
                self.assertFalse(sent.is_set(), "two transfers entered the same busy lane")
            finally:
                release.set()

            old.future.result(timeout=2)
            self.assertTrue(sent.wait(1), "idle lane lost L1's pre-Gate handoff")
            manager.sender.submit(lambda: None).result(timeout=2)
            self.assertEqual(old.phase, "closed")
            self.assertEqual(first.ipc.pulls, [(1, 64, 5)], "expired L0 tail was submitted")
            self.assertEqual(current.phase, "early")
            self.assertEqual(second.ipc.pulls, [(1, 64, 3)])
            self.assertEqual([f.phase for f in current.flights], ["early"])
            manager.gate(current)
            manager.compete(current, manager.rts[1], None)
            manager.dispatch(current)

            # Use the normal shared histogram and a real ReplicaCache plan.
            target = manager.rts[2]
            ready = manager.published(current, target, batch.key)
            _, shared = observe_with_ready(target, batch.seq, ready)
            demand = target.prepare_placement(0)
            self.assertEqual(demand.transfers, ((1, 64, 3),))
            target_window = type(current)(batch.key, 2, target.cache.generation, None)
            plan = manager.adopt(target_window, target, demand, shared, ready)
            self.assertEqual(plan.transfers, demand.transfers if arm == "C" else ())
            self.assertTrue(all(t[64].eq(0 if arm == "C" else 3).all() for t in target.weights))
            self.assertIsNone(manager.fault)

    def test_pending_device_event_hands_off_to_next_layer(self):
        for arm in "CD":
            for native_rows in (1, 3):
                with self.subTest(arm=arm, native_rows=native_rows):
                    self._overlap(arm, native_rows, inside_driver=False)

    def test_blocked_copy_local_does_not_stall_next_prediction(self):
        for arm in "CD":
            for native_rows in (1, 3):
                with self.subTest(arm=arm, native_rows=native_rows):
                    self._overlap(arm, native_rows, inside_driver=True)
