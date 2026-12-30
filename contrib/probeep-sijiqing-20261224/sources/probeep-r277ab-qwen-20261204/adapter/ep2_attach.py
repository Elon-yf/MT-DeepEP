"""Scoped Qwen EXTEND attachment for private, independent 2-rank Prefills.

A-light never imports this file. Warm only after all native layer runtimes
exist. Real routing remains authoritative; the predictor owns no model output.
"""
from contextlib import ExitStack, contextmanager
from functools import wraps
from itertools import count
from pathlib import Path
from struct import Struct
from threading import get_ident
import json
import os

if __package__:
    from .ep2_sidecar import LIMIT, Sidecar, Landing
    from .ep2_layer_trace import LayerTrace, _wrap
else:
    from ep2_sidecar import LIMIT, Sidecar, Landing
    from ep2_layer_trace import LayerTrace, _wrap


def batch_layout(batch, rank):
    lengths = list(batch.extend_seq_lens_cpu)
    prefixes = list(batch.extend_prefix_lens_cpu)
    total = sum(lengths)
    padded = total + total % 2
    if (rank not in (0, 1) or len(lengths) != len(prefixes) or not lengths
            or batch.batch_size != len(lengths) or min(lengths) <= 0 or min(prefixes) < 0
            or batch.input_ids.shape != (padded,) or batch.positions.shape != (padded,)
            or batch.extend_num_tokens != padded):
        raise RuntimeError("unqualified EP2 EXTEND layout")
    half = padded // 2
    valid = min(half, total - rank * half)
    return dict(lengths=lengths, prefixes=prefixes, padded=padded, valid=valid, offset=rank * half)


def source_slice(i, value, layout):
    if i:
        if not isinstance(value, tuple) or len(value) != 2:
            raise RuntimeError("expected fused RMSNorm residual")
        value = value[1]
    if value.shape != (layout["padded"] // (2 if i else 1), 2048):
        raise RuntimeError("incorrect residual ownership")
    start = 0 if i else layout["offset"]
    return value[start:start + layout["valid"]]


# EP2 has two ordered banks of 16 resident IDs (-1 or 0..127). Carry all
# slots losslessly in the existing histogram exchange, not a probabilistic hash.
_RESIDENT_IDS = Struct("<32b")
_RESIDENT_WORDS = Struct("<8i")
_NOTE = Struct(f"={12 + LIMIT}i")  # epoch/layer/generation, ready IDs, version and two banks


class _ReadyBuffers:
    """Per-layer storage, owned only by the EXTEND thread, allocated at warmup."""
    def __init__(self, device):
        import torch
        device = torch.device(device)
        host = dict(device="cpu", dtype=torch.int32, pin_memory=device.type != "cpu")
        n = _NOTE.size // 4
        self.note = torch.empty(n, **host)
        self.note_bytes = memoryview(self.note.numpy()).cast("B")
        self.packed = torch.empty(128 + n, dtype=torch.int32, device=device)
        self.received = torch.empty((2, 128 + n), dtype=torch.int32, device=device)
        self.cpu = torch.empty((2, 128 + n), **host)
        self.wire = self.received.view(-1)
        self.hist, self.tail = self.packed[:128], self.packed[128:]
        self.counts = self.received[:, :128]
        self.valid = True

    def exchange(self, rt, hist, note):
        import torch.distributed as dist
        if not self.valid or hist.device != self.packed.device:
            raise RuntimeError("unsafe readiness buffer reuse")
        # Never overwrite a pinned upload after a failed collective. On success
        # the existing blocking histogram read also fences this stream's upload.
        self.valid = False
        _NOTE.pack_into(self.note_bytes, 0, *note)
        self.tail.copy_(self.note, non_blocking=True)
        self.hist.copy_(hist)
        dist.all_gather_into_tensor(self.wire, self.packed, group=rt.metadata)
        rt.counts.copy_(self.counts)
        self.cpu.copy_(self.received)
        self.valid = True
        return self.cpu


def observe_with_ready(rt, sequence, local):
    """Use the original mandatory histogram rendezvous, never a speculative collective."""
    import torch
    rt.owner_dispatch_layout = rt.buffer.get_dispatch_layout(rt.selected, 128, async_finish=True)
    _, _, hist, _, event = rt.owner_dispatch_layout
    event.current_stream_wait()
    if hist.shape != (128,) or hist.dtype != torch.int32 or len(local) > LIMIT:
        raise RuntimeError("unexpected native count matrix")
    key = [sequence, rt.diagnostic_layer, rt.cache.generation]
    # Equal commit counts alone do not guarantee equal native P2P schedules.
    cache = rt.cache
    version = -1 if cache.weight_version is None else cache.weight_version
    banks = _RESIDENT_IDS.pack(*cache.residents[0], *cache.residents[1])
    state = [version, *_RESIDENT_WORDS.unpack(banks)]
    note = key + list(local) + [-1] * (LIMIT - len(local)) + state
    cpu = rt._ep2_ready.exchange(rt, hist, note)
    rt.dynamic_plan_calls += 1
    rt.count_gpu_to_host_reads += 1
    shared = []
    for dst, row in enumerate(cpu[:, 128:].tolist()):
        if row[3 + LIMIT:] != state:
            raise RuntimeError("rank replica cache disagreement")
        experts = tuple(e for e in row[3:3 + LIMIT] if e != -1)
        if (row[:3] != key or len(set(experts)) != len(experts)
                or any(e // 64 != 1 - dst for e in experts)):
            raise RuntimeError("rank epoch, generation, or expert disagreement")
        shared.append(experts)
    if set(shared[rt.rank]) != set(local):
        raise RuntimeError("lost readiness announcement")
    return cpu[:, :128].sum(0).tolist(), tuple(shared)


class Batch:
    def __init__(self, manager, seq, layout, trace, host):
        self.m, self.seq, self.meta, self.trace = manager, seq, layout, trace
        self.key = f"{host}:extend:{seq}"
        self.windows, self.actual = {}, {}
        self.owner = get_ident()

    def feature(self, i, value):
        from sglang.srt.layers.communicator import get_attn_tp_context
        if (i != len(self.windows) or get_attn_tp_context().input_scattered
                or (i and self.windows[i-1].phase != "closed")):
            raise RuntimeError("unsupported layer order, overlap or attention sharding")
        rows = source_slice(i, value, self.meta) if i < 47 else None
        self.windows[i] = self.m.begin(self.key, i, rows, self.trace)

    def gate(self, i, value):
        window = self.windows[i]
        self.m.gate(window)
        if value.topk_ids.shape != (self.meta["padded"] // 2, 8):
            raise RuntimeError("unexpected source Top-8 layout")
        if i and self.m.arm == "accuracy":
            self.actual[i] = value.topk_ids[:self.meta["valid"]].detach().clone()

    def placement(self, native):
        def prepare(rt, weight_version, *, force_plan=False):
            if force_plan or get_ident() != self.owner:
                return native(rt, weight_version, force_plan=force_plan)
            i = rt.diagnostic_layer
            if weight_version != 0 or self.m.rts[i] is not rt:
                raise RuntimeError("unqualified runtime or weight change")
            w = self.windows[i]
            # C uses the same readiness exchange and arbitration as D.
            # Only D may replace native cold transfers or publish scratch.
            if self.m.arm in ("C", "D") and i:
                local = self.m.published(self.windows[i-1], rt, self.key)
                ready = []
                def observe():
                    if self.trace:
                        self.trace.mark(i, "histogram_start")
                    counts, shared = observe_with_ready(rt, self.seq, local)
                    if self.trace:
                        self.trace.mark(i, "histogram_end")
                    ready.append(shared)
                    return counts
                with ExitStack() as scope:
                    _wrap(scope, rt, "observe", lambda _: observe)
                    update = native(rt, weight_version)
                shared, = ready
                update = self.m.adopt(w, rt, update, shared, local)
            else:
                update = native(rt, weight_version)
            if self.m.arm != "accuracy":
                return self.m.compete(w, rt, update)
            w.phase = "native"
            return update
        return prepare

    def sent(self, native):
        def submit(transfers, weights, *args, **kwargs):
            result = native(transfers, weights, *args, **kwargs)
            if get_ident() == self.owner and self.windows:
                i = len(self.windows) - 1
                if weights is self.m.rts[i].weights:
                    self.m.native_submitted(self.windows[i])
            return result
        return submit

    def dispatch(self, native):
        def run(*args, **kwargs):
            if get_ident() == self.owner:
                self.m.dispatch(self.windows[len(self.windows) - 1])
            return native(*args, **kwargs)
        return run

    @contextmanager
    def capture(self, layers, module):
        with ExitStack() as scope:
            for i, layer in enumerate(layers):
                norm = layer.input_layernorm
                if i == 0:
                    handle = norm.register_forward_pre_hook(lambda _, args: self.feature(0, args[0]))
                else:
                    def post(_, args, out, i=i):
                        if not args or getattr(args[0], "_sglang_needs_allreduce_fusion", False):
                            raise RuntimeError("unsupported hidden-state fusion")
                        self.feature(i, out)
                    handle = norm.register_forward_hook(post)
                scope.callback(handle.remove)
            for buffer in {id(rt.buffer): rt.buffer for rt in self.m.rts}.values():
                _wrap(scope, buffer, "dispatch", self.dispatch)
            if self.trace:
                scope.enter_context(self.trace.capture(layers))
                if self.m.arm == "D":
                    for landing in self.m.landing.values():
                        self.trace.observe_promotions(scope, landing)
            # Register after the trace hooks and prepend: close early admission
            # at Top-8 return, before the observer can copy IDs and weights.
            # Keep the feature hooks behind their source-ready markers.
            for i, layer in enumerate(layers):
                hook = layer.mlp.topk.register_forward_hook(
                    lambda _, args, out, i=i: self.gate(i, out), prepend=True)
                scope.callback(hook.remove)
            if self.m.arm in ("C", "D"):
                _wrap(scope, module, "transfer_ops", self.sent)
            _wrap(scope, module.HighThroughputExpertRuntime, "prepare_placement", self.placement)
            try:
                yield
                if len(self.windows) != 48 or any(w.phase != "closed" for w in self.windows.values()):
                    raise RuntimeError("missing layer, Gate or Dispatch on real path")
            except BaseException:
                # Revoke before unwinding hooks. A failed native path may
                # have advanced only some of the replica generations.
                self.m.abort(self.windows.values())
                raise

    def finish(self, path, identity):
        if self.m.arm != "accuracy" and not self.trace:
            return
        for w in self.windows.values():
            self.m.seal(w)
        if self.trace:
            self.trace.write_jsonl(path)
            return
        rows = []
        for target in range(1, 48):
            actual = self.actual[target].cpu().tolist()
            predicted = self.windows[target-1].prediction.top8
            if len(actual) != len(predicted) or any(len(set(row)) != 8 or min(row)<0 or max(row)>127 for row in actual):
                raise RuntimeError("invalid actual Top-8 or coverage")
            hits = sum(len(set(x).intersection(y)) for x,y in zip(predicted, actual, strict=True))
            rows.append(dict(identity, target=target, predicted=predicted, actual=actual,
                             hits=hits, slots=8*len(actual), batch_meta=self.meta))
        with path.open("a") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")

def _accuracy_readback(learned, launch_identity, run, host, rank):
    """Once, after the native warm forward, never on a timed prediction path."""
    from hashlib import sha256
    import torch
    if __package__:
        from . import ep2_rank
    else:
        import ep2_rank
    doc = ep2_rank._identity(launch_identity, False)
    worker = ep2_rank._runtime(doc, False)
    device = learned.device
    if ((doc["run_id"], doc["host"]) != (run, host)
            or doc != ep2_rank._identity(os.environ["R277AB_EP2_RANK_JSON"], False)
            or not (worker["rank"] == worker["ep_rank"] == learned.rank == rank == device.index)
            or device.type != "musa" or len(learned.learned) != 47):
        raise RuntimeError("incorrect accuracy worker or predictor count")
    identity = {k: worker[k] for k in ("run_id", "host", "rank", "pid", "gpu_uuid",
                                      "physical_gpu_expected", "logical_gpu")}
    shapes = ((1024, 2048), (1024,), (128, 1024), (128,))
    for target, state in enumerate(learned.learned, 1):
        if type(state.target) is not int or state.target != target or len(state.tensors) != len(shapes):
            raise RuntimeError("wrong Learned target or tensor count")
        digest = sha256()
        for tensor, shape in zip(state.tensors, shapes, strict=True):
            if tensor.device != device or tensor.dtype != torch.float32 or tuple(tensor.shape) != shape:
                raise RuntimeError("wrong Learned tensor placement, precision or shape")
            # Logical row-major FP32 bytes, in the order consumed by predict_top8.
            value = tensor.detach().cpu().contiguous().numpy()
            digest.update(memoryview(value).cast("B"))
        row = dict(identity, target=target, checkpoint_sha256=state.checkpoint_sha256,
                   fp32_sha256=digest.hexdigest())
        line = ("PROBEEP_EP2_LEARNED " + json.dumps(row, separators=(",", ":")) + "\n").encode("ascii")
        if len(line) > 1500 or os.write(1, line) != len(line):
            raise RuntimeError("incomplete Learned readback receipt")


def _bind(layers, arm, group, rank, weights, detailed):
    import torch
    if tuple(layer.layer_id for layer in layers) != tuple(range(48)):
        raise RuntimeError("expected a single 48-layer Qwen stage")
    rts = []
    for i, layer in enumerate(layers):
        expert = layer.mlp.experts
        rt = expert.forward_impl._predictor_bf16_lookup(expert)
        c = layer.layer_communicator
        layout = c.layer_scatter_modes.layer_input_mode.name
        if (rt is None or (rt.rank, rt.world, rt.home, rt.slots, rt.diagnostic_layer)
                != (rank, 2, 64, 80, i) or rt.predictor_replica is not None
                or rt.planner is None or rt.calibration is None
                or getattr(rt, "_predictor_quarantined", False)
                or layout != ("SCATTERED" if i else "TP_ATTN_FULL")
                or (layer.mlp.ep_size, layer.mlp.tp_size) != (2, 1)):
            raise RuntimeError(f"invalid warmed Qwen EP2 layer {i}")
        if i:
            fn = c._communicate_with_all_reduce_and_layer_norm_fn
            ctx = c._context
            if (getattr(fn, "func", fn).__qualname__ !=
                    "CommunicateWithAllReduceAndLayerNormFn._scatter_hidden_states_and_residual"
                    or str(fn.keywords["residual_input_mode"]) != "ScatterMode.SCATTERED"
                    or (ctx.attn_tp_rank, ctx.attn_tp_size, ctx.attn_dp_size, ctx.attn_cp_size,
                        ctx.tp_rank, ctx.tp_size) != (rank, 2, 1, 1, rank, 2)):
                raise RuntimeError("unverified EP row ownership")
        rts.append(rt)
    if len(set(map(id, rts))) != 48:
        raise RuntimeError("runtime shared across layers")
    # Diagnostic runs all reserve the same isolated landing space. Never
    # alias a native replica slot. A-light is outside this module altogether.
    storage = {}
    if detailed or arm in ("C", "D"):
        storage = {i: tuple(torch.empty_like(t[:LIMIT]) for t in rts[i].weights)
                   for i in range(1, 48)}
    if arm == "A":
        return None, storage
    if __package__:
        from .ep2_predict import LearnedSide
    else:
        from ep2_predict import LearnedSide
    learned = LearnedSide(weights, rts[0].device, rank, LIMIT)
    landings = {}
    if arm in ("C", "D"):
        if os.environ.get("PROBEEP_MUSA_IPC_SYNC_COPY") == "1":
            raise RuntimeError("synchronous IPC disabled")
        stream = torch.musa.Stream(device=rts[0].device)
        stream.wait_stream(torch.musa.current_stream(rts[0].device))
        for i in range(1, 48):
            rts[i]._ep2_ready = _ReadyBuffers(rts[i].device)
            landings[i] = Landing(rts[i], group, stream, storage[i])
    return Sidecar(arm, learned, rts, landings), storage


def capture_active(root, identity, was_active):
    """A client run begins after both independent P→D smoke paths succeed.

    Keep smoke output intact, outside the subsequent warmup+measured files.
    This check is only reached on the diagnostic and accuracy paths.
    """
    marker = root / "CAPTURE.json"
    if not os.path.lexists(marker):
        if was_active:
            raise RuntimeError("capture boundary disappeared")
        return False
    if (marker.resolve(strict=True) != marker or not marker.is_file()
            or marker.stat().st_size > 2048
            or json.loads(marker.read_bytes()) != {k: identity[k] for k in
                                                    ("run_id", "host", "source", "arm")}):
        raise RuntimeError("invalid capture boundary")
    return True


def _close_ep2_peer(side, group, doc, identity):
    """Only after ingress stops, with both schedulers and their Gloo group alive.

    Use the release's close() unchanged. Keep separate strong references to
    producer events and banks until *both* consumers have closed every import.
    On failure the service owner must retain the runners and abort this stop;
    never retry a partially closed set, or run a collective from atexit.
    """
    import torch.distributed as dist
    rank, arm = identity["rank"], side.arm
    if (arm not in ("C", "D") or group is None or dist.get_backend(group) != "gloo"
            or dist.get_world_size(group) != 2 or dist.get_rank(group) != rank
            or tuple(dist.get_process_group_ranks(group)) != (0, 1)
            or side._owner != get_ident() or side._stopped or hasattr(side, "_ep2_exports")):
        raise RuntimeError("invalid or repeated EP2 peer stop")
    contract = (doc["run_id"], doc["host"], tuple(doc["physical_cards"]), arm)
    peer = 1 - rank

    def agree(phase, error):
        rows = [None, None]
        item = (phase, contract, rank, identity["pid"], identity["gpu_uuid"], error is None)
        dist.all_gather_object(rows, item, group=group)
        if (rows[rank] != item or any(row[:3] != (phase, contract, i) or row[5] is not True
                                      for i, row in enumerate(rows))
                or rows[0][3] == rows[1][3] or rows[0][4] == rows[1][4]):
            raise RuntimeError("EP2 peer stop rejected: " + phase) from error

    failure = None
    try:
        local = side.drain_local()
        if (not local["local_device_drained"] or local["rank"] != rank or local["arm"] != arm
                or set(side.landing) != set(range(1, 48))):
            raise RuntimeError("incomplete EP2 drain or landing set")
        ipcs = []
        for i in range(1, 48):
            bank = side.landing[i]
            ipc = bank.ipc
            if (bank.rt is not side.rts[i] or bank.rt.diagnostic_layer != i
                    or ipc.cpu_group is not group or ipc.rank != rank or ipc.world != 2
                    or not ipc.destination_stream_copies or ipc.owners_by_expert
                    or ipc.closed or ipc.exported_slices or ipc.peer_stream_owners
                    or ipc.peer_streams or ipc.producer_ready is None
                    or set(ipc.ready_events) != {peer} or set(ipc.owners) != {peer}
                    or len(ipc.owners[peer]) != 3 or len(ipc.home_weights) != 3):
                raise RuntimeError(f"invalid EP2 IPC inventory at layer {i}")
            ipcs.append(ipc)
        if len({id(h) for ipc in ipcs for h in ipc.owners[peer]}) != 141:
            raise RuntimeError("duplicate EP2 IPC handle")
        side._ep2_exports = tuple((ipc.producer_ready, ipc.home_weights) for ipc in ipcs)
    except Exception as exc:
        failure = exc
    agree("drained", failure)

    try:
        for ipc in ipcs:
            ipc.close(synchronize=False, collective=False)
            if not ipc.closed or ipc.owners or ipc.ready_events:
                raise RuntimeError("incomplete EP2 import close")
    except Exception as exc:
        failure = exc
    agree("imports_closed", failure)
    del side._ep2_exports
    return dict(identity, **local, closed_layers=len(ipcs), peer_imports_closed=True)


def install():
    import torch.distributed as dist
    from probeep_runtime import musa_prefill
    from sglang.srt.distributed.parallel_state import get_tp_group
    from sglang.srt.model_executor.model_runner import ModelRunner
    native = ModelRunner.forward_extend
    if getattr(native, "_ep2_active", False):
        raise RuntimeError("duplicate EP2 attachment")
    def get(k):
        return os.environ["PROBEEP_EP2_" + k]
    arm, host, run, source = map(get, ("ARM", "HOST", "RUN_ID", "SOURCE"))
    detailed = get("TRACE") == "1" and arm != "accuracy"
    root, weights = Path(get("OUT")), Path(get("WEIGHTS"))
    if (arm not in ("A", "B", "C", "D", "accuracy") or host not in ("79", "83")
            or source not in ("replay36", "live") or get("TRACE") not in ("0", "1")
            or root != Path("/out") / run or root.parent != Path("/out")
            or (arm == "A" and not detailed)):
        raise RuntimeError("invalid private run identity")
    # Only the formal replay client has a sealed request/room contract.
    # Never load or hook the scheduler for light timing, smoke or live traffic.
    schedule = None
    if source == "replay36" and (detailed or arm == "accuracy"):
        if __package__:
            from . import ep2_schedule_identity as schedule
        else:
            import ep2_schedule_identity as schedule
        schedule.install()
    bound = None
    launch_identity = os.environ.get("R277AB_EP2_RANK_JSON")
    recording = False
    seq = count()

    @wraps(native)
    def extend(runner, batch, *args, **kwargs):
        nonlocal bound, recording
        if batch.forward_mode.name != "EXTEND":
            return native(runner, batch, *args, **kwargs)
        group = get_tp_group().cpu_group
        rank = dist.get_rank(group)
        if (runner.model.attn_cp_size != 1 or dist.get_world_size(group) != 2
                or dist.get_world_size() != 2 or dist.get_backend(group) != "gloo"):
            raise RuntimeError("expected independent EP2")
        layers = runner.model.model.layers
        if bound is None:
            result = native(runner, batch, *args, **kwargs)
            side, reservation = _bind(layers, arm, group, rank, weights, detailed)
            if arm == "accuracy" and source == "replay36":
                _accuracy_readback(side.learned, launch_identity, run, host, rank)
            bound = (runner, side, reservation, os.getpid(), group)
            root.mkdir(exist_ok=True, parents=True)
            warm = "PROBEEP_EP2_WARM " + json.dumps(dict(host=host, run=run, arm=arm, rank=rank,
                  coverage=48, learned=0 if arm == "A" else 47, excluded=True))
            if arm == "accuracy" and source == "replay36":
                line = (warm + "\n").encode("ascii")
                if os.write(1, line) != len(line):
                    raise RuntimeError("incomplete accuracy warmup marker")
            else:
                print(warm, flush=True)
            return result
        if bound[0] is not runner:
            raise RuntimeError("runner identity changed")
        step = next(seq)
        layout = batch_layout(batch, rank)
        identity = dict(run_id=run, arm=arm, host=host, source=source, rank=rank,
                        batch_id=f"{host}:extend:{step}")
        if detailed or arm == "accuracy":
            recording = capture_active(root, identity, recording)
            # Keep raw token coordinates for attribution; resolve after forward.
            tensors = {name: getattr(batch, name).detach().clone()
                       for name in ("input_ids", "positions", "req_pool_indices")}
        trace = LayerTrace(**identity, batch_meta=layout) if detailed else None
        if arm == "A":
            with trace.capture(layers):
                result = native(runner, batch, *args, **kwargs)
        else:
            current = Batch(bound[1], step, layout, trace, host)
            with current.capture(layers, musa_prefill):
                result = native(runner, batch, *args, **kwargs)
        if detailed or arm == "accuracy":
            layout.update({name: v.cpu().tolist() for name, v in tensors.items()})
            total = sum(layout["lengths"])
            expected = [pos for start, n in zip(layout["prefixes"], layout["lengths"], strict=True)
                        for pos in range(start, start+n)]
            if (layout["positions"][:total] != expected or any(layout["input_ids"][total:])
                    or any(layout["positions"][total:])
                    or len(set(layout["req_pool_indices"])) != len(layout["lengths"])):
                raise RuntimeError("invalid packed token identities")
            if recording and schedule is not None:
                schedule.bind(layout)
            if trace:
                trace.batch_meta.update(layout)
            prefix = "" if recording else "smoke-"
            path = root / f"{prefix}{arm}-{host}-rank{rank}.jsonl"
            if arm == "A":
                trace.write_jsonl(path)
            else:
                current.finish(path, identity)
        return result

    def stop_owner(runner):
        # Explicit service-stop callback only. The scheduler must stop
        # ingress first and keep native groups and both processes alive.
        if bound is None or runner is not bound[0] or bound[1] is None or bound[3] != os.getpid():
            raise RuntimeError("no matching active EP2 sidecar")
        if __package__:
            from . import ep2_rank
        else:
            import ep2_rank
        doc = ep2_rank._identity(os.environ["R277AB_EP2_RANK_JSON"], False)
        if (doc["run_id"], doc["host"]) != (run, host):
            raise RuntimeError("wrong EP2 drain run or host")
        if launch_identity is None or doc != ep2_rank._identity(launch_identity, False):
            raise RuntimeError("EP2 drain card assignment changed")
        identity = ep2_rank._runtime(doc, False)
        if identity["rank"] != bound[1].learned.rank:
            raise RuntimeError("wrong EP2 drain rank")
        return doc, identity

    def drain_local(runner):
        _, identity = stop_owner(runner)
        local = bound[1].drain_local()
        return dict(identity, **local)

    def close_peer(runner):
        doc, identity = stop_owner(runner)
        if get_tp_group().cpu_group is not bound[4]:
            raise RuntimeError("EP2 CPU group replaced")
        return _close_ep2_peer(bound[1], bound[4], doc, identity)

    if arm != "A":
        extend._ep2_drain_local = drain_local
    if arm in ("C", "D"):
        extend._ep2_close_peer = close_peer
    extend._ep2_active = True
    ModelRunner.forward_extend = extend
