"""One diagnostic EXTEND, one Prefill rank. Never install on a TTFT run.

Capture uses the existing eager Qwen/ProbeEP paths. Host times bound only
the native submission call, not device execution. Hooks add no stream waits
or per-layer device readbacks. Seal all
side producers before write_jsonl: only that out-of-forward step resolves events.
"""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps
import json
from pathlib import Path
from threading import get_ident
from time import monotonic_ns


MAIN = ("layer_start", "feature_ready", "gate_ready", "hotspots_ready",
        "dispatch_start", "dispatch_end", "ffn_start", "ffn_end",
        "combine_start", "combine_end", "layer_end")
PREDICT = ("prediction_done", "prediction_ready")
PRICES = ("ms_per_route", "transfer_ms", "route_ms", "control_ms", "rebuild_ms", "min_gain_ms")


def _native_state(rt):
    """Host metadata only. Never read weights, events or scratch on the device."""
    cache = rt.cache
    prices = getattr(rt, "calibration", None)

    def layout(value):
        return None if value is None else tuple((n, tuple(rows)) for n, rows in value)

    return dict(residents=tuple(tuple(bank) for bank in cache.residents),
                generation=cache.generation, weight_version=cache.weight_version,
                committed_request=cache._committed_request,
                committed_route_map=cache._committed_route_map,
                execution_layout=layout(getattr(rt, "execution_layout", None)),
                owner_execution_layout=layout(getattr(rt, "owner_execution_layout", None)),
                calibration={k: prices[k] for k in PRICES if k in prices} if prices else None,
                ffn_workspaces={str(n): dict(counts=tuple(ffn.counts), recv_rows=ffn.recv_rows,
                                              graph=ffn.graph is not None)
                                for n, ffn in getattr(rt, "ffn_by_slots", {}).items()})


def _wrap(scope, obj, name, wrapper):
    """Compose with existing instance overrides, and restore the exact owner."""
    own = name in vars(obj)
    original = getattr(obj, name)
    patched = wraps(original)(wrapper(original))
    setattr(obj, name, patched)

    def restore():
        if getattr(obj, name) is not patched:
            raise RuntimeError(f"another owner changed {name} during layer capture")
        if own:
            setattr(obj, name, original)
        else:
            delattr(obj, name)

    scope.callback(restore)


class _AfterWait:
    """Timestamp only when the original consumer actually orders completion."""

    def __init__(self, ready, callback):
        self.ready = ready
        self.callback = callback

    def current_stream_wait(self, *args, **kwargs):
        result = self.ready.current_stream_wait(*args, **kwargs)
        self.callback()
        return result


class LayerTrace:
    def __init__(self, *, run_id, arm, source, host, rank, batch_id,
                 batch_meta=None, capture_routes=True, simulated_device=None):
        simulated = source == "simulation"
        if (source not in ("replay36", "live", "simulation")
                or simulated != (simulated_device is not None)
                or arm not in ("A", "B", "C", "D") or host not in ("79", "83")
                or type(rank) is not int or rank not in (0, 1)
                or not all(isinstance(v, str) and v.strip() for v in (run_id, batch_id))):
            raise ValueError("invalid EP2 identity or clock source")
        if simulated:
            self.device = simulated_device
        else:
            import torch
            self.device = torch.musa
        self.identity = dict(run_id=run_id, arm=arm, source=source,
                             clock="simulated" if simulated else "device",
                             host=host, rank=rank, batch_id=batch_id)
        self.batch_meta = dict(batch_meta or {})
        self.capture_routes = capture_routes
        self._rows = {}
        self._routes = {}
        self._dispatch_ids = {}
        self._transfers = set()
        self._promotion_calls = {}
        self._origin = self.timing_event()
        self._active = self._captured = self._written = False

    def timing_event(self):
        return self.device.Event(enable_timing=True)

    def _record(self, stream=None):
        event = self.timing_event()
        event.record(self.device.current_stream() if stream is None else stream)
        return event

    def _row(self, layer):
        if type(layer) is not int or not 0 <= layer < 48 or self._written:
            raise ValueError("invalid layer or sealed trace")
        if layer not in self._rows:
            self._rows[layer] = dict(self.identity, layer=layer,
                                     batch_meta=self.batch_meta, events={},
                                     stage_events={}, decisions=[], transfers=[])
        return self._rows[layer]

    def mark(self, layer, name, *, stream=None, event=None):
        """Attach a same-device event or record one on the producing stream."""
        if not isinstance(name, str) or not name or (stream is not None and event is not None):
            raise ValueError("invalid device marker")
        if name in PREDICT and (layer == 47 or self.identity["arm"] == "A"):
            raise ValueError("prediction forbidden on this arm or layer")
        key = "events" if name in MAIN + PREDICT else "stage_events"
        events = self._row(layer)[key]
        if name in events:
            raise ValueError(f"duplicate L{layer} {name}")
        events[name] = self._record(stream) if event is None else event
        return events[name]

    def decision(self, layer, **fields):
        """Host-only evidence; decision timestamps never enter the device clock."""
        self._row(layer)["decisions"].append(fields)

    def transfer(self, layer, transfer_id, kind, *, destination, expert, slot,
                 logical_bytes, start=None, ready=None, **details):
        """One destination-side ticket. All times must come from timing events.

        Never derive a physical counter from tensor sizes. When only the batch
        completion bound is known, omit both per-ticket device timestamps.
        """
        if (kind not in ("predicted", "native")
                or kind == "predicted" and (self.identity["arm"] not in ("C", "D") or layer == 47)
                or type(destination) is not int or destination not in (0, 1)
                or type(expert) is not int or not 0 <= expert < 128 or expert // 64 == destination
                or type(slot) is not int or slot < 0
                or type(logical_bytes) is not int or logical_bytes <= 0
                or not isinstance(transfer_id, str) or not transfer_id.strip()
                or {"id", "start_ns", "ready_ns", "counter", "source_layer", "target_layer"} & details.keys()):
            raise ValueError("invalid EP2 transfer")
        if destination != self.identity["rank"]:
            return
        if transfer_id in self._transfers:
            raise ValueError("duplicate transfer")
        self._transfers.add(transfer_id)
        record = dict(id=transfer_id, kind=kind, source_layer=layer,
                      target_layer=layer + int(kind == "predicted"),
                      destination=destination, expert=expert, slot=slot,
                      logical_bytes=logical_bytes, **details)
        if start is not None:
            record["start_ns"] = start
        if ready is not None:
            record["ready_ns"] = ready
        self._row(layer)["transfers"].append(record)

    def observe_promotions(self, scope, landing):
        """Time only completed scratch → live submissions on the consumer stream.

        The envelope includes host gaps and the existing reuse fence. It sits
        inside hotspots → dispatch, and is not a wire or DMA counter.
        """
        rt = landing.rt
        layer = rt.diagnostic_layer
        if (not self._active or self.identity["arm"] != "D"
                or rt.rank != self.identity["rank"] or not 1 <= layer <= 47
                or layer in self._promotion_calls):
            raise ValueError("invalid promotion observer")
        sizes = tuple(w[0].numel() * w.element_size() for w in landing.bank)
        if (len(sizes) != 3 or len(set(sizes)) != 1 or not sizes[0]
                or sizes != tuple(w[0].numel() * w.element_size() for w in rt.weights)):
            raise ValueError("mismatched scratch and live projections")
        calls = self._promotion_calls[layer] = []

        def timed(original):
            def call(flight, slot):
                c = flight.candidate
                if (self.device.current_stream() != rt.stream or c.layer != layer
                        or c.destination != rt.rank or flight.size != sum(sizes)):
                    raise RuntimeError("promotion stream, rank, layer or size mismatch")
                start = self._record(rt.stream)
                result = original(flight, slot)
                end = self._record(rt.stream)
                calls.append(dict(transfer_id=flight.key, destination=rt.rank,
                                  expert=c.expert, scratch_slot=c.slot, slot=slot,
                                  generation=flight.generation, projection_bytes=sizes,
                                  logical_bytes=flight.size, start_ns=start, end_ns=end))
                return result
            return call

        _wrap(scope, landing, "promote", timed)

    def _model_hooks(self, scope, layer):
        i = layer.layer_id

        def pre(module, name):
            def stamp(_module, _args):
                self.mark(i, name)
            scope.callback(module.register_forward_pre_hook(stamp, prepend=True).remove)

        def post(module, name, observe=None):
            def stamp(_module, _args, output):
                event = self.mark(i, name)
                if observe:
                    observe(output, event)
            scope.callback(module.register_forward_hook(stamp, prepend=True).remove)

        def norm(output, event):
            if i and isinstance(output, tuple) and len(output) == 2 and output[1] is not None:
                # Fused residual addition has completed; the normalized
                # attention operand is output[0], never the Learned input.
                self.mark(i, "feature_ready", event=event)

        def gate(output, event):
            ids, weights = output.topk_ids, output.topk_weights
            if len(ids.shape) != 2 or ids.shape[1] != 8 or weights.shape != ids.shape:
                raise ValueError("expected Qwen logical Top-8")
            if self.capture_routes:
                self.mark(i, "route_snapshot_start", event=event)
                self._routes[i] = (ids.detach().clone(), weights.detach().clone())
                self.mark(i, "route_snapshot_end")

        pre(layer, "layer_start")
        if i == 0:
            # On the qualified Qwen path L0 receives the embedding directly.
            pre(layer.input_layernorm, "feature_ready")
        pre(layer.input_layernorm, "norm_start")
        post(layer.input_layernorm, "norm_end", norm)
        pre(layer.self_attn, "attention_start")
        post(layer.self_attn, "attention_end")
        pre(layer.mlp.gate, "gate_start")
        post(layer.mlp.gate, "gate_projection_end")
        pre(layer.mlp.topk, "topk_start")
        post(layer.mlp.topk, "gate_ready", gate)
        post(layer, "layer_end")

    @contextmanager
    def capture(self, layers, *, runtime_module=None, simulated_runtimes=None):
        """Use once around a qualified non-warmup, eager EXTEND forward."""
        if self._captured:
            raise RuntimeError("one trace per actual batch/chunk")
        if runtime_module is None:
            from probeep_runtime import musa_prefill as runtime_module
        elif self.identity["source"] != "simulation":
            raise ValueError("runtime injection only for simulation")
        layers = tuple(layers)
        if tuple(layer.layer_id for layer in layers) != tuple(range(48)):
            raise ValueError("expected all 48 ordered Qwen layers")
        # At capture entry every native runtime has already been warmed.
        # Snapshot outside the model, never between Gate and the vote.
        rts = None
        if simulated_runtimes is not None:
            if self.identity["source"] != "simulation":
                raise ValueError("simulated runtimes on a real trace")
            rts = tuple(simulated_runtimes)
        elif self.identity["source"] == "replay36":
            rts = tuple(x.mlp.experts.forward_impl._predictor_bf16_lookup(x.mlp.experts)
                        for x in layers)
        if rts is not None:
            if (len(rts) != 48 or len(set(map(id, rts))) != 48 or
                    any(rt is None or rt.diagnostic_layer != i or rt.rank != self.identity["rank"]
                        for i, rt in enumerate(rts))):
                raise RuntimeError("missing, reordered or reused native runtime")
            for i, rt in enumerate(rts):
                self._row(i)["native_entry"] = _native_state(rt)
        with ExitStack() as scope:
            for layer in layers:
                self._model_hooks(scope, layer)
            self._runtime_hooks(scope, runtime_module, rts)
            self._origin.record(self.device.current_stream())
            self._captured = self._active = True
            try:
                yield self
            finally:
                self._active = False
        if rts is not None:
            for i, rt in enumerate(rts):
                self._row(i)["native_exit"] = _native_state(rt)

    def _runtime_hooks(self, scope, mod, rts):
        # Only the actual runtime.forward owns this context. In particular the
        # model's lazy calibrate() also calls the planner, buffer, and CompactFFN.
        active = ContextVar("ep2_trace_forward", default=None)
        owner = get_ident()

        def forward(native):
            def call(rt, *args, **kwargs):
                if get_ident() != owner:
                    return native(rt, *args, **kwargs)
                i = rt.diagnostic_layer
                if rts is not None and rts[i] is not rt:
                    raise RuntimeError("native runtime changed after entry snapshot")
                if (rt.rank, rt.world, rt.home, rt.slots) != (self.identity["rank"], 2, 64, 80):
                    raise ValueError("expected a qualified BF16 EP2 runtime")
                token = active.set(rt)
                with ExitStack() as local:
                    local.callback(active.reset, token)
                    self._buffer_hooks(local, rt, i)
                    self.mark(i, "runtime_start")
                    result = native(rt, *args, **kwargs)
                    self.mark(i, "runtime_end")
                    # The pinned runtime reads this input without modifying it.
                    # Copy before the next EXTEND can reuse the staging tensor,
                    # after the original cutoff and all three timed MoE stages.
                    if i in self._dispatch_ids:
                        self.mark(i, "dispatch_snapshot_start")
                        self._dispatch_ids[i] = self._dispatch_ids[i].detach().clone()
                        self.mark(i, "dispatch_snapshot_end")
                    row = self._row(i)
                    row["native_batch_count"] = len(row.get("native_batches", ()))
                    row["native_transfer_count"] = sum(
                        len(b["members"]) for b in row.get("native_batches", []))
                    # Immutable snapshots: the runtime reuses the same FFN
                    # workspace and replica cache on subsequent requests.
                    row["placement"] = {k: rt.last_placement[k] for k in
                                        ("requested", "admitted", "owner_loads", "decisions")
                                        if k in rt.last_placement}
                    row["placement"]["reason"] = rt.last_placement.get("admission", {}).get("reason")
                    return result
            return call

        def wrap_stage(name):
            def wrapper(native):
                def call(obj, *args, **kwargs):
                    rt = active.get()
                    if rt is None or (obj is not rt and obj is not rt.ffn):
                        return native(obj, *args, **kwargs)
                    i = rt.diagnostic_layer
                    self.mark(i, name + "_start")
                    result = native(obj, *args, **kwargs)
                    end = self.mark(i, name + "_end")
                    if name == "ffn":
                        self._ffn_rows(i, rt, obj)
                    elif name == "placement":
                        row = self._row(i)
                        reason = rt.last_placement.get("admission", {}).get("reason")
                        if ("hotspots_ready" not in row["events"] and result is None
                                and reason in ("compute_gain_bound", "cold_transfer_gain_bound")):
                            # The owner-only fast path bypasses the selector.
                            # An empty decision exists at this boundary, not
                            # at gate_ready; reuse its event without more work.
                            self.mark(i, "hotspots_ready", event=end)
                            row.update(hotspots_state="bypassed_empty", native_candidates=())
                    return result
                return call
            return wrapper

        def selector(native):
            def call(loads, candidates, *args, **kwargs):
                rt = active.get()
                if rt is not None:
                    i = rt.diagnostic_layer
                    row = self._row(i)
                    if "hotspots_ready" not in row["events"]:
                        self.mark(i, "hotspots_ready")
                    row["native_candidates"] = tuple(candidates)
                    row["hotspots_state"] = "candidates" if candidates else "empty"
                return native(loads, candidates, *args, **kwargs)
            return call

        def submit(native):
            def call(transfers, weights, rank, group, home=16):
                rt = active.get()
                if rt is None or weights is not rt.weights:
                    return native(transfers, weights, rank, group, home)
                # The native submit runs on weight_stream; Batch.sent wraps
                # this hook and re-opens speculative sends only on its return.
                # Reuse the original Work handles, never install extra waits.
                if self.identity["clock"] == "device" and self.device.current_stream() != rt.weight_stream:
                    raise RuntimeError("native P2P was not submitted on its weight stream")
                start = self._record()
                host_submit_ns = monotonic_ns()
                works = native(transfers, weights, rank, group, home)
                host_return_ns = monotonic_ns()
                if works:
                    self._native_batch(rt, transfers, weights, start, host_submit_ns, host_return_ns)
                return works
            return call

        runtime = mod.HighThroughputExpertRuntime
        _wrap(scope, runtime, "forward", forward)
        _wrap(scope, runtime, "prepare_placement", wrap_stage("placement"))
        _wrap(scope, runtime, "observe", wrap_stage("histogram"))
        _wrap(scope, mod, "select_critical_migrations", selector)
        _wrap(scope, mod, "transfer_ops", submit)
        # gemms/reduce may run in warmup and again during the same MUSAGraph
        # capture, then not in Python at all on graph replay. Never put a
        # diagnostic event into a captured graph or time warmup as the GEMM.
        for method, stage in (("__call__", "ffn"), ("prepare_routes", "ffn_routes"),
                              ("stage_input", "ffn_pack")):
            _wrap(scope, mod.CompactFFN, method, wrap_stage(stage))

    def _buffer_hooks(self, scope, rt, i):
        def timed(name):
            def wrapper(native):
                def call(*args, **kwargs):
                    self.mark(i, name + "_start")
                    result = native(*args, **kwargs)
                    self.mark(i, name + "_returned")
                    if name == "dispatch":
                        self._row(i)["dispatch_counts"] = tuple(result[3])
                        if self.capture_routes and self.identity["source"] != "live" and (
                                "topk_idx" in kwargs or self.identity["source"] == "replay36"):
                            physical = kwargs["topk_idx"]
                            if i not in self._routes or physical.shape != self._routes[i][0].shape:
                                raise ValueError("physical Dispatch and logical Gate shapes differ")
                            self._dispatch_ids[i] = physical
                    ready = _AfterWait(result[-1], lambda: self.mark(i, name + "_end"))
                    return (*result[:-1], ready)
                return call
            return wrapper

        def commit(native):
            def call(update):
                # Native work.wait() and the weight stream dependency precede
                # commit. Dispatch may already have hidden some or all of it.
                batches = self._row(i).get("native_batches", [])
                if batches:
                    if self.identity["clock"] == "device" and self.device.current_stream() != rt.stream:
                        raise RuntimeError("native commit does not run on the FFN consumer stream")
                    end = self._record()
                    for b in batches:
                        b.setdefault("consumer_ready_bound_ns", end)
                return native(update)
            return call

        _wrap(scope, rt.buffer, "dispatch", timed("dispatch"))
        _wrap(scope, rt.buffer, "combine", timed("combine"))
        _wrap(scope, rt.cache, "commit", commit)

    def _native_batch(self, rt, transfers, weights, start, host_submit_ns, host_return_ns):
        i = rt.diagnostic_layer
        batches = self._row(i).setdefault("native_batches", [])
        group = f"{self.identity['batch_id']}:L{i}:native:{len(batches)}"
        sizes = tuple(w[0].numel() * w.element_size() for w in weights)
        batches.append(dict(id=group, submit_boundary_ns=start, members=tuple(transfers),
                            host_submit_ns=host_submit_ns, host_return_ns=host_return_ns,
                            boundary_kind="weight_stream_before_submit_to_consumer_before_commit",
                            projection_bytes=sizes, generation=rt.cache.generation))
        for n, (dst, slot, expert) in enumerate(transfers):
            self.transfer(i, f"{group}:{n}", "native", destination=dst, expert=expert,
                          slot=slot, logical_bytes=sum(sizes), group=group,
                          generation=rt.cache.generation)

    def _ffn_rows(self, i, rt, ffn):
        counts = tuple(ffn.counts)
        row = self._row(i)
        if (counts != row.get("dispatch_counts") or len(counts) not in (64, 80)
                or sum(counts) != ffn.positions.numel() or sum(ffn.padded) != ffn.input.shape[0]):
            raise ValueError("FFN rows do not match this dispatch/workspace")
        residents = tuple(rt.cache.residents[rt.rank])
        row["ffn"] = dict(counts=counts, padded=tuple(ffn.padded),
                          recv_rows=ffn.recv_rows, actual_rows=sum(counts),
                          replica_rows=sum(counts[64:]), residents=residents,
                          generation=rt.cache.generation, weight_version=rt.cache.weight_version)

    def write_jsonl(self, path):
        """Append once to a single-writer per-run, per-rank diagnostic file."""
        if self._active or not self._captured or self._written:
            raise RuntimeError("capture is not closed or was already written")

        def ns(event):
            event.synchronize()
            value = round(self._origin.elapsed_time(event) * 1_000_000)
            if value < 0:
                raise ValueError("device marker precedes trace origin")
            return value

        self._origin.synchronize()
        data = []
        for i, row in sorted(self._rows.items()):
            item = dict(row)
            for field in ("events", "stage_events"):
                item[field] = {k: ns(v) for k, v in row[field].items()}
            if i in self._routes:
                ids, weights = self._routes[i]
                item["routes"] = dict(ids=ids.cpu().tolist(), weights=weights.cpu().tolist())
            if i in self._dispatch_ids:
                item["dispatch_ids"] = self._dispatch_ids[i].cpu().tolist()
            for field, markers in (("native_batches", ("submit_boundary_ns", "consumer_ready_bound_ns")),
                                   ("transfers", ("start_ns", "ready_ns"))):
                item[field] = [{k: ns(v) if k in markers else v for k, v in ticket.items()}
                               for ticket in row.get(field, ())]
            if i in self._promotion_calls:
                item["local_promotions"] = [
                    dict(call, start_ns=ns(call["start_ns"]), end_ns=ns(call["end_ns"]))
                    for call in self._promotion_calls[i]]
            item["missing_main"] = [k for k in MAIN if k not in item["events"]]
            data.append(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
        if not data:
            raise ValueError("empty forward: no diagnostic events")
        with Path(path).open("a", encoding="utf-8") as out:
            out.writelines(data)
        self._written = True
        return len(data)
