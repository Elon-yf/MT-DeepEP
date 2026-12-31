"""Private Qwen4 BF16/D: real PR1 admission, next-layer prediction, one IPC writer.

Only dispatch IDs change, never the model's logical Top8 or weights. Never wait
for a speculative copy. A cold current-layer winner may fill for a future use.
"""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

import q4plan as pr
from q4ipc import Bank, forecast


class Probe:
    def __init__(self):
        self.enabled = False
        self.current = self.bank = self.pending = None
        self.submit_error = None
        self.step = 0
        # P0 diagnostics: forecast misses must remain a safe no-op.
        self.forecast_status = "none"
        self.forecast_miss_reason = None
        self.prediction_plan = None
        # Host-side diagnostics only.  These timers are kept separate from
        # asynchronous MUSA event timing printed by q4ipc; they never claim
        # that an async copy has completed.
        self._last_ipc_poll_us = 0
        self._last_ipc_submit_us = 0

    def pause(self):
        if self.enabled or self.bank is not None:
            raise RuntimeError("Qwen4 runs exactly one rebalance before bind")

    def bind(self, manager, ep, meta):
        from q4layout import _agree
        from q4calibrate import calibrate
        def local():
            self._prepare(manager, ep, meta)
            return None, (self.sha, self.size, self.shapes)
        _agree(ep, "probe-prepare", local)
        self.bank = Bank(self.rank, self.group, self.size, self.weights[0])
        self.price = calibrate(self, ep)
        self.enabled = True
        print(f"Q4_PR1_BOUND {self.rank} cpu_search_abi=1 {self.sha} {self.size}", flush=True)

    def _prepare(self, manager, ep, meta):
        self.pause()
        assert manager._completed_rebalances == 1 and os.environ["Q4_PROBEEP"] == "1"
        assert list(ep.ranks) == list(range(8)) and dist.get_backend(ep.cpu_group) == "gloo"
        self.rank, self.group, self.device_group = ep.rank_in_group, ep.cpu_group, ep.device_group
        self.table = meta.physical_to_logical_map_cpu.numpy().copy()
        assert self.table.shape == (40, 280)
        self.geometry = [pr.prepare(row) for row in self.table]
        self.weights = manager._get_model().routed_experts_weights_of_layer
        sample = self.weights[0]
        shapes = tuple(tuple(t.shape) for t in sample)
        assert set(shapes) == {(35,1024,2048),(35,2048,512)}
        self.shapes = shapes
        for layer in range(40):
            parts = self.weights[layer]
            assert tuple(tuple(t.shape) for t in parts) == shapes
            assert all(t.dtype == torch.bfloat16 and t.size(0) == 35 and t[0].is_contiguous() for t in parts)
        self.size = sum(t[0].numel() * t.element_size() for t in sample)
        assert self.size == 6291456
        raw = Path(os.environ["Q4_PRICES"]).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        self.sha = sha
        assert sha == os.environ["Q4_PRICES_SHA256"]
        cfg = json.loads(raw)
        from q4calibrate import base_values
        self.base = base_values(cfg, os.environ["Q4_LAYOUT_SHA256"])
        self.cache = [[torch.empty_like(t[0]) for t in self.weights[l]] for l in range(40)]
        self.slots = [{} for _ in range(40)]
        self.history = [deque(maxlen=16) for _ in range(40)]
        self.hist = torch.empty((8, 281), device=sample[0].device, dtype=torch.int32)
        self.verify = torch.empty(8, dtype=torch.int64)
        self.parts = [torch.empty_like(self.verify) for _ in range(8)]
        self.stats = Counter()
        self.provenance = [{} for _ in range(40)]
        self.future = None
        self.flag = torch.empty(1, dtype=torch.int32)
        self.message = torch.empty(10, dtype=torch.int64)
        if self.rank == 0:
            self.steps = (Path(os.environ['Q4CLOCK_DIR']) / 'steps.jsonl').open('x')
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='q4-forecast')
        self.prediction = None

    def layer(self, layer):
        self.current = None
        if not self.enabled or torch.musa.is_current_stream_capturing():
            return
        if layer == 0:
            self.step += 1
            self.previous = None
            self.prediction = None
            self.prediction_plan = None
            self.decisions = []
            self.forecast_status = "none"
            self.forecast_miss_reason = None
        self.current = layer
        self.expect = None
        self.action = None

    def restore(self):
        if self.bank is not None:
            self.bank.restore()
        self.current = None

    def _receive(self, layer):
        addr = self.bank.ptr.value
        stream = torch.musa.current_stream()
        for t in self.cache[layer]:
            length = t.numel() * t.element_size()
            self.bank.check(self.bank.rt.musaMemcpyAsync(t.data_ptr(), addr, length, 3, stream.musa_stream))
            addr += length
        self.bank.consumed = torch.musa.Event()
        self.bank.consumed.record(stream)

    def _progress(self):
        # Same branch on all EP ranks. The writer records its event after both parts.
        self._last_ipc_poll_us = 0
        if self.pending is None:
            return
        poll_start = time.perf_counter_ns()
        ready = self.bank.poll()
        self._last_ipc_poll_us = (time.perf_counter_ns() - poll_start) // 1000
        if not ready:
            return
        layer, s, dst = self.pending
        if self.bank.sent:
            print("Q4_PR1_IPC", self.step, layer, s, dst, self.size,
                  self.bank.start.elapsed_time(self.bank.event), flush=True)
        if self.rank == dst:
            self._receive(layer)
        self.slots[layer][dst] = s
        self.provenance[layer][dst] = self.ticket
        self.pending = None
        self.stats["ready"] += 1
        return self.ticket

    def _consensus(self, layer, plan):
        self.verify.zero_()
        self.verify[0] = layer
        if plan is not None:
            self.verify.numpy()[1:7] = (1, plan.source, plan.victim, plan.alternate, plan.rows, plan.ready)
        self.verify[7] = int(self.bank.consumed is not None and not self.bank.consumed.query())
        dist.all_gather(self.parts, self.verify, group=self.group)
        if not all(torch.equal(x[:7], self.verify[:7]) for x in self.parts):
            raise RuntimeError("ProbeEP proposal mismatch across EP ranks")
        return self.pending is None and not any(x[7] for x in self.parts)

    def _send(self, layer, plan, origin):
        assert not plan.ready and self.pending is None
        submit_start = time.perf_counter_ns()
        self.bank.send(self.weights, (layer, plan.source, plan.victim))
        # This is only host API submission time.  The MUSA copy is asynchronous
        # and its completion remains represented by Bank.poll()/the event.
        self._last_ipc_submit_us = (time.perf_counter_ns() - submit_start) // 1000
        self.pending = (layer, plan.source, plan.victim // 35)
        self.stats["sent"] += 1
        self.ticket = dict(id=self.stats["sent"], step=self.step, layer=layer, source=plan.source,
                           dst=plan.victim // 35, origin=origin)
        return self.ticket

    def _counts(self, ids):
        if ids.ndim != 2 or ids.shape[1] != 8 or ids.dtype != torch.int64:
            raise ValueError("Qwen4 expected int64 physical Top8")
        flat = ids.flatten()
        mask = flat != -1
        self.hist.zero_()
        self.hist[self.rank].scatter_add_(0, flat.masked_fill((flat < 0) | (flat >= 280), 280), mask.int())
        dist.all_reduce(self.hist, group=self.device_group)
        host = self.hist.cpu().numpy()
        if host[:,280].any():
            raise RuntimeError("invalid physical expert in EP8 Top8")
        return host[:,:280]

    def _install(self, l, plan):
        dst, row = divmod(plan.victim, 35)
        if not self._valid_plan_geometry(l, plan):
            raise RuntimeError("invalid plan geometry")
        if not plan.ready or self.slots[l].get(dst) != plan.source:
            raise RuntimeError("unpublished expert")
        if self.rank != dst:
            return
        assert self.bank.live is None
        live = [t[row] for t in self.weights[l]]
        for saved, w in zip(self.bank.saved, live):
            saved.copy_(w)
        self.bank.live = live
        for w, replacement in zip(live, self.cache[l]):
            w.copy_(replacement)

    def _valid_plan_geometry(self, layer, plan):
        """Check that a plan still names a legal duplicate in this layer.

        The prediction is produced asynchronously and may outlive a layout
        update.  Numeric bounds alone are insufficient: victim and alternate
        must be two physical slots for the same logical expert, while the
        source must be a distinct expert on a different rank.  Keep this
        check local and cheap so malformed/stale plans fall back before any
        weight replacement or ID redirect.
        """
        try:
            table = np.asarray(self.table)
            source = int(plan.source)
            victim = int(plan.victim)
            alternate = int(plan.alternate)
            if table.ndim != 2 or not (0 <= int(layer) < table.shape[0]):
                return False
            if not all(0 <= x < 280 for x in (source, victim, alternate)):
                return False
            if source == victim or victim == alternate:
                return False
            source_rank, victim_rank = source // 35, victim // 35
            alternate_rank = alternate // 35
            if source_rank == victim_rank or source_rank == alternate_rank:
                return False
            if int(table[layer, victim]) != int(table[layer, alternate]):
                return False
            # The source is the unique hot expert being borrowed; it must not
            # be the same logical expert as the victim's duplicate pool.
            if int(table[layer, source]) == int(table[layer, victim]):
                return False
            if int(np.count_nonzero(table[layer] == table[layer, source])) != 1:
                return False
            return True
        except (AttributeError, IndexError, TypeError, ValueError, OverflowError):
            return False

    def route(self, ids, layout):
        l = self.current
        if l is None:
            return ids, layout
        start = time.perf_counter_ns()
        counts_start = time.perf_counter_ns()
        by_rank = self._counts(ids)
        counts_us = (time.perf_counter_ns() - counts_start) // 1000
        raw = by_rank.sum(0)
        self.raw = self.expect = raw
        self._last_ipc_submit_us = 0
        progress_start = time.perf_counter_ns()
        published = self._progress()
        progress_us = (time.perf_counter_ns() - progress_start) // 1000
        ipc_poll_us = getattr(self, "_last_ipc_poll_us", 0)
        ipc_submit_us = getattr(self, "_last_ipc_submit_us", 0)
        self._submit(l)
        issued = consumed = None
        pred = self.prediction or {}
        self.prediction = None
        # The only plan allowed on the request path is the immutable plan
        # published by the previous layer's background predictor.  The old
        # current-layer pr.choose/native search is deliberately absent here:
        # an unready/missing plan falls back to owner-only execution.
        plan = getattr(self, "prediction_plan", None)
        self.prediction_plan = None
        audit = {"candidates": 0, "native_calls": 0, "predicted": 0,
                 "resident": 0, "current": 0}
        choice_async_status = "owner_fallback"
        if plan is not None:
            geometry_ok = self._valid_plan_geometry(l, plan)
            source_ok = (geometry_ok and 0 <= plan.source < 280 and
                         0 <= plan.victim < 280 and 0 <= plan.alternate < 280 and
                         int(raw[plan.source]) > 0)
            if not geometry_ok:
                plan = None
                self.forecast_status = "soft_fallback"
                self.forecast_miss_reason = "invalid_plan_geometry"
            # A prefetch sent at the previous layer may complete between
            # offer() and this route().  Promote the immutable proposal to a
            # ready plan only from the local publication record; never rerun
            # choose/native search on this path.
            if plan is not None and source_ok:
                dst, _ = divmod(plan.victim, 35)
                if self.slots[l].get(dst) == plan.source:
                    plan = pr.Plan(plan.source, plan.victim, plan.alternate,
                                   plan.rows, True, plan.kind, plan.gain_ms)
                elif plan.ready:
                    # A producer may mark a plan ready from its own state, but
                    # the consumer must have the same local publication record
                    # before touching FFN weights.  Treat a missing publication
                    # as a soft miss instead of indexing absent provenance.
                    plan = None
                    self.forecast_status = "soft_fallback"
                    self.forecast_miss_reason = "ready_plan_unpublished"
            if plan is None:
                pass
            elif not source_ok:
                plan = None
                self.forecast_status = "soft_fallback"
                self.forecast_miss_reason = "unsafe_plan"
            else:
                rows = min(int(plan.rows), int(raw[plan.source]))
                if rows <= 0:
                    plan = None
                    self.forecast_status = "soft_fallback"
                    self.forecast_miss_reason = "invalid_plan_rows"
                    choice_async_status = "owner_fallback"
                else:
                    plan = pr.Plan(plan.source, plan.victim, plan.alternate, rows,
                                   plan.ready, plan.kind, plan.gain_ms)
                    audit["predicted"] = 1
                    choice_async_status = "ready_plan"
        consensus_start = time.perf_counter_ns()
        free = self._consensus(l, plan)
        consensus_us = (time.perf_counter_ns() - consensus_start) // 1000
        action, demand = "home", None
        if plan is not None and not plan.ready:
            demand = plan
            if free:
                issued = self._send(l, plan, "demand")
                action = "demand_fill"
            else:
                # A speculative demand that cannot start now is not a
                # consumable plan.  Do not leave it marked as predicted: the
                # next layer must take the owner path and record a soft miss.
                plan = None
                demand = None
                action = "home"
                self.forecast_status = "soft_fallback"
                self.forecast_miss_reason = "nonready_plan_not_ready"
                choice_async_status = "owner_fallback"
                audit["predicted"] = 0
        if plan is not None and plan.ready and not free:
            plan = None
            consumed = None
            action = "home"
            self.forecast_status = "soft_fallback"
            self.forecast_miss_reason = "ready_plan_not_ready"
            choice_async_status = "owner_fallback"
            audit["predicted"] = 0
        if plan is not None and plan.ready:
            dst = plan.victim // 35
            consumed = self.provenance[l].get(dst)
            if (consumed is None or consumed.get('layer') != l or
                    consumed.get('step') != self.step or
                    consumed.get('source') != plan.source or
                    consumed.get('dst') != dst):
                plan = None
                consumed = None
                action = "home"
                self.forecast_status = "soft_fallback"
                self.forecast_miss_reason = "ready_plan_missing_provenance"
                choice_async_status = "owner_fallback"
                audit["predicted"] = 0
            else:
                self._install(l, plan)
                ids = pr.redirect(ids, plan, by_rank[:self.rank, plan.source].sum())
                self.expect = pr.projected(raw, plan)
                self.stats["routed"] += 1
                self.stats["rows"] += plan.rows
                action = "consume"
                layout = None
        self.action = dict(layer=l, raw_rows=int(raw.sum()), action=action,
                           published=published, issued=issued, consumed=consumed, early=None,
                           fill=asdict(demand) if demand and free else None,
                           choice=asdict(plan) if plan else None,
                           choice_async_status=choice_async_status,
                           forecast_status=self.forecast_status,
                           forecast_miss_reason=self.forecast_miss_reason,
                           **audit,
                           counts_us=counts_us,
                           progress_us=progress_us,
                           ipc_poll_us=ipc_poll_us,
                           ipc_submit_us=ipc_submit_us,
                           consensus_us=consensus_us,
                           forecast_us=None,
                           broadcast_us=None,
                           offer_consensus_us=None,
                           observe_us=None,
                           decision_us=(time.perf_counter_ns() - start) // 1000)
        return ids, layout

    @staticmethod
    def _predict(layer, history, raw, geometry, slots, prices):
        start = time.perf_counter_ns()
        predicted = np.clip(np.rint(forecast(history, raw)[0]), 0, 65536).astype(np.int64)
        plan, audit = pr.choose(geometry, predicted, slots, {}, prices, cold=True)
        return layer, plan, (time.perf_counter_ns()-start)//1000

    def _submit(self, l):
        # Submission is deliberately non-blocking.  Every skip is recorded so
        # the experiment can distinguish a cold/missing/late prediction from a
        # genuine no-candidate decision.  The current route never waits for this
        # worker and therefore falls back to the owner layout safely.
        if self.rank:
            return
        if l == 39:
            self.forecast_status = "skipped_final_layer"
            self.forecast_miss_reason = "final_layer"
            return
        if self.raw.sum() < 16384:
            self.forecast_status = "skipped_small_batch"
            self.forecast_miss_reason = "raw_rows_below_threshold"
            return
        if len(self.history[l+1]) < 2:
            self.forecast_status = "skipped_cold_history"
            self.forecast_miss_reason = "history_lt_2"
            return
        try:
            if self.future is not None:
                if not self.future.done():
                    self.forecast_status = "late_previous"
                    self.forecast_miss_reason = "previous_future_not_done"
                    return  # Never enqueue a backlog or wait for an old prediction.
                # Retrieving a completed result here prevents an exception from
                # escaping on rank 0; _offer converts it to a soft miss.
                self.future.result()
            self.forecast_key = (self.step, l+1)
            self.future = self.pool.submit(self._predict, l+1, tuple(self.history[l+1]), self.raw,
                                           self.geometry[l+1], dict(self.slots[l+1]), self.price)
            self.forecast_status = "submitted"
            self.forecast_miss_reason = None
        except Exception as exc:
            # Prediction failures are diagnostics, never a reason to strand the
            # other ranks in the route collective.
            self.submit_error = exc
            self.forecast_status = "soft_fallback"
            self.forecast_miss_reason = "submit_exception"

    def _take(self, layer):
        if self.rank != 0:
            return None
        if self.future is None:
            self.forecast_status = "miss_no_future"
            self.forecast_miss_reason = "no_future"
            return None
        if not self.future.done():
            self.forecast_status = "late"
            self.forecast_miss_reason = "future_not_done"
            return None
        try:
            result = self.future.result()
        except Exception:
            # The caller records a soft miss and continues with the owner layout.
            self.future = None
            self.forecast_status = "soft_fallback"
            self.forecast_miss_reason = "forecast_exception"
            return None
        self.future = None
        if self.forecast_key != (self.step, layer):
            self.forecast_status = "miss_stale_key"
            self.forecast_miss_reason = "stale_step_or_layer"
            return None
        if result[0] != layer:
            self.forecast_status = "miss_wrong_layer"
            self.forecast_miss_reason = "wrong_layer"
            return None
        self.forecast_status = "ready"
        self.forecast_miss_reason = None
        return result

    def _offer(self, l):
        if l == 39 or self.raw.sum() < 16384:
            return
        msg = self.message
        msg.zero_()
        if not self.rank:
            # Keep the rank-0 message shape fixed.  msg[8] is a small status
            # code propagated to every rank for auditability; a miss is a safe
            # owner-only fallback rather than a collective failure.
            try:
                if self.submit_error is not None:
                    self.forecast_status = "soft_fallback"
                    self.forecast_miss_reason = "submit_exception"
                    self.submit_error = None
                hit = self._take(l+1)
                if hit:
                    _, proposal, us = hit
                    msg[0], msg[1] = 1, us
                    if proposal is not None:
                        msg.numpy()[2:8] = (1, proposal.source, proposal.victim, proposal.alternate,
                                            proposal.rows, proposal.ready)
                else:
                    # no proposal is a normal miss; do not raise on peers
                    msg[0] = 0
                msg[8] = {"ready": 1, "submitted": 2, "late": 3,
                          "soft_fallback": 4}.get(self.forecast_status, 0)
            except Exception as exc:
                self.submit_error = None
                self.forecast_status = "soft_fallback"
                self.forecast_miss_reason = "offer_exception"
                msg.zero_()
                msg[8] = 4
        broadcast_start = time.perf_counter_ns()
        dist.broadcast(msg, src=0, group=self.group)
        self.action["broadcast_us"] = (time.perf_counter_ns() - broadcast_start) // 1000
        status_codes = {1: "ready", 2: "submitted", 3: "late", 4: "soft_fallback"}
        if int(msg[8]) in status_codes:
            self.action["forecast_status"] = status_codes[int(msg[8])]
            if status_codes[int(msg[8])] in ("late", "soft_fallback"):
                self.action["forecast_miss_reason"] = self.forecast_miss_reason or status_codes[int(msg[8])]
        if not msg[0]:
            return
        self.action["forecast_us"] = int(msg[1])
        if msg[2]:
            s,v,a,n,ready = map(int,msg[3:8])
            plan = pr.Plan(s, v, a, n, bool(ready), "predicted", 0.0)
            # Immutable full plan is broadcast once and consumed by the next
            # layer; no current-layer search is performed in route().
            self.prediction = {v//35:s}
            self.prediction_plan = plan
            self.action["forecast"] = dict(source=s, victim=v, alternate=a,
                                           rows=n, ready=bool(ready))
            consensus_start = time.perf_counter_ns()
            early_free = self._consensus(l+1,plan)
            self.action["offer_consensus_us"] = (time.perf_counter_ns() - consensus_start) // 1000
            if early_free and not ready:
                self.action["early"] = self._send(l+1, plan, "forecast")
                self.action["ipc_submit_us"] = self._last_ipc_submit_us
                self.stats["prefetch"] += 1

    def observe(self, counts):
        l = self.current
        if l is None:
            return
        observe_start = time.perf_counter_ns()
        try:
            actual = np.asarray(counts)
            expected = self.expect[self.rank*35:(self.rank+1)*35]
            match = self.action is not None and np.array_equal(actual, expected)
        except Exception:
            match = False
        self.flag.fill_(int(match))
        dist.all_reduce(self.flag, op=dist.ReduceOp.MIN, group=self.group)
        if not self.flag[0]:
            raise RuntimeError(f"PR1 dispatch mismatch layer={l} rank={self.rank}")
        self.decisions.append(self.action)
        if self.raw.sum() >= 16384:
            if l > 0 and self.previous is not None:
                self.history[l].append(np.stack((self.previous, self.raw)))
            self.previous = self.raw
        else:
            self.previous = None
        self._offer(l)
        self.action["observe_us"] = (time.perf_counter_ns() - observe_start) // 1000
        if l == 39:
            assert len(self.decisions) == 40
            if self.rank == 0:
                from q4clock import clock
                row = json.dumps(dict(step=self.step, clock_step=clock.step, stats=dict(self.stats),
                                      layers=self.decisions), separators=(",", ":"), allow_nan=False)
                print(row, file=self.steps, flush=True)
                print("Q4_PR1_STEP", row, flush=True)


policy = Probe()
