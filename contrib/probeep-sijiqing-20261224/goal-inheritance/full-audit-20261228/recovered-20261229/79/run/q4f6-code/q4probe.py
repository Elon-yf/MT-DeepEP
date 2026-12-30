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
            self.decisions = []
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
        if self.pending is None or not self.bank.poll():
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
        self.bank.send(self.weights, (layer, plan.source, plan.victim))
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

    def route(self, ids, layout):
        l = self.current
        if l is None:
            return ids, layout
        start = time.perf_counter_ns()
        by_rank = self._counts(ids)
        raw = by_rank.sum(0)
        self.raw = self.expect = raw
        published = self._progress()
        self._submit(l)
        issued = consumed = None
        pred = self.prediction or {}
        self.prediction = None
        # Real counts, not a match against a preselected prediction. Never block
        # on a pending fill and never allow an unready expert into the FFN.
        plan, audit = pr.choose(self.geometry[l], raw, self.slots[l], pred, self.price,
                                cold=self.pending is None)
        free = self._consensus(l, plan)
        action, demand = "home", None
        if plan is not None and not plan.ready:
            demand = plan
            if free:
                issued = self._send(l, plan, "demand")
                action = "demand_fill"
            else:
                action = "busy"
            # Price the actually executable subset, even if another expert won
            # the copy. _progress cannot overwrite this cache until a later layer.
            plan, ready = pr.choose(self.geometry[l], raw, self.slots[l], pred, self.price, cold=False)
            audit["native_calls"] += ready["native_calls"]
            self._consensus(l, plan)
        if plan is not None:
            consumed = self.provenance[l][plan.victim // 35]
            assert consumed['source'] == plan.source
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
                           choice=asdict(plan) if plan else None, **audit,
                           decision_us=(time.perf_counter_ns() - start) // 1000)
        return ids, layout

    @staticmethod
    def _predict(layer, history, raw, geometry, slots, prices):
        start = time.perf_counter_ns()
        predicted = np.clip(np.rint(forecast(history, raw)[0]), 0, 65536).astype(np.int64)
        plan, audit = pr.choose(geometry, predicted, slots, {}, prices, cold=True)
        return layer, plan, (time.perf_counter_ns()-start)//1000

    def _submit(self, l):
        if self.rank or l == 39 or self.raw.sum() < 16384 or len(self.history[l+1]) < 2:
            return
        try:
            if self.future is not None:
                if not self.future.done():
                    return  # Never enqueue a backlog or wait for an old prediction.
                self.future.result()
            self.forecast_key = (self.step, l+1)
            self.future = self.pool.submit(self._predict, l+1, tuple(self.history[l+1]), self.raw,
                                           self.geometry[l+1], dict(self.slots[l+1]), self.price)
        except Exception as exc:
            # Only rank zero has a future. Report failures through the next
            # shared offer instead of stranding peers in the route collective.
            self.submit_error = exc

    def _take(self, layer):
        if self.rank != 0 or self.future is None or not self.future.done():
            return None
        result = self.future.result()
        self.future = None
        if self.forecast_key != (self.step, layer):
            return None
        assert result[0] == layer
        return result

    def _offer(self, l):
        if l == 39 or self.raw.sum() < 16384:
            return
        msg = self.message
        msg.zero_()
        if not self.rank:
            try:
                if self.submit_error is not None:
                    raise self.submit_error
                hit = self._take(l+1)
                if hit:
                    _, proposal, us = hit
                    msg[0], msg[1] = 1, us
                    if proposal is not None:
                        msg.numpy()[2:8] = (1, proposal.source, proposal.victim, proposal.alternate,
                                            proposal.rows, proposal.ready)
            except Exception as exc:
                self.submit_error = exc
                msg[0] = -1
        dist.broadcast(msg, src=0, group=self.group)
        if msg[0] < 0:
            raise RuntimeError("background prediction failed on rank 0") from self.submit_error
        if not msg[0]:
            return
        self.action["forecast_us"] = int(msg[1])
        if msg[2]:
            s,v,a,n,ready = map(int,msg[3:8])
            plan = pr.Plan(s,v,a,n,bool(ready),"predicted",0.0)
            self.prediction = {v//35:s}
            self.action["forecast"] = dict(source=s,victim=v,rows=n,ready=bool(ready))
            if self._consensus(l+1,plan) and not ready:
                self.action["early"] = self._send(l+1, plan, "forecast")
                self.stats["prefetch"] += 1

    def observe(self, counts):
        l = self.current
        if l is None:
            return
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
        if l == 39:
            assert len(self.decisions) == 40
            if self.rank == 0:
                from q4clock import clock
                row = json.dumps(dict(step=self.step, clock_step=clock.step, stats=dict(self.stats),
                                      layers=self.decisions), separators=(",", ":"), allow_nan=False)
                print(row, file=self.steps, flush=True)
                print("Q4_PR1_STEP", row, flush=True)


policy = Probe()
