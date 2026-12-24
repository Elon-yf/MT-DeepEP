"""Opt-in predictor for the pinned EP2 Qwen eager Prefill batch layout."""

import json
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
from inspect import getsourcefile
from itertools import count
from pathlib import Path
from weakref import WeakSet

from batch_evidence import BatchEvidence
from competition import HOME
from expert_probe import ExpertStages, replace
from resident_placement import ResidentPolicy
from shadow_accuracy import ShadowTop8
from gate_probe import GateStages
from sglang_placement import LayerSelection, install as bind_placement

SCATTER = "CommunicateWithAllReduceAndLayerNormFn._scatter_hidden_states_and_residual"
TARGETS = tuple(range(1, 48))
RUNNER_SHA = "08389e1cc20979644973cfeaf55ec7fa5435950e8ea49a54ecfa8e0b7012965f"
COMM_SRC = "5733ab3568e4c38d91d07af5460b044a4f08c8a48a902952a2105033fdabd783"
QWEN_SRC = "50b0cc59f83e10bc3501c570d1ce77e5c9a25af0dd2dbad6ebec41fa3ab10da8"
PREDICTOR_ROOT = "/runs/promoe-predictor-learned-train01-qwen/results"


def _agree(dist, group, value):
    if dist.get_world_size(group) != 2 or dist.get_backend(group) != "gloo":
        raise RuntimeError("expected two Gloo control ranks")
    peers = [None, None]
    dist.all_gather_object(peers, value, group=group)
    return peers


def qualify_coordinates(ids, positions, requests, prefixes, lengths):
    """Read request / absolute position identities, with at most one TP pad."""
    if len(requests) != len(prefixes) or len(requests) != len(lengths) or not requests:
        raise ValueError("incomplete eager EXTEND batch metadata")
    if len(set(requests)) != len(requests) or any(
        prefix < 0 or length <= 0
        for prefix, length in zip(prefixes, lengths, strict=True)
    ):
        raise ValueError("invalid request IDs or extension lengths")
    real = tuple(
        (str(request), pos)
        for request, prefix, length in zip(requests, prefixes, lengths, strict=True)
        for pos in range(prefix, prefix + length)
    )
    n = len(real)
    if (
        len(ids) != len(positions)
        or len(ids) != n + n % 2
        or list(positions[:n]) != [row[1] for row in real]
        or any(ids[n:])
        or any(positions[n:])
    ):
        raise ValueError("packed input and EXTEND positions disagree")
    keys = real + (None,) * (n % 2)
    half = len(keys) // 2
    groups = tuple(
        tuple(row for row in part if row is not None)
        for part in (keys[:half], keys[half:])
    )
    return keys, groups


def qualify_batch(batch, sequence):
    req = batch.req_pool_indices.tolist()
    positions, ids = batch.positions.tolist(), batch.input_ids.tolist()
    keys, groups = qualify_coordinates(
        ids, positions, req, batch.extend_prefix_lens_cpu, batch.extend_seq_lens_cpu
    )
    if batch.batch_size != len(req) or batch.extend_num_tokens != len(keys):
        raise ValueError("unexpected eager EXTEND batch dimensions")
    digest = sha256(json.dumps([ids, keys], separators=(",", ":")).encode()).hexdigest()
    return f"ep2-extend:{sequence}:{digest}", keys, groups


def check_communicator(target, rank):
    chosen = target._communicate_with_all_reduce_and_layer_norm_fn
    implementation = getattr(chosen, "func", chosen)
    scope = target._context
    if (
        implementation.__qualname__ != SCATTER
        or str(chosen.keywords["residual_input_mode"]) != "ScatterMode.SCATTERED"
        or (
            scope.attn_tp_rank,
            scope.attn_tp_size,
            scope.attn_dp_size,
            scope.attn_cp_size,
            scope.tp_rank,
            scope.tp_size,
        )
        != (rank, 2, 1, 1, rank, 2)
    ):
        raise ValueError("target did not select the qualified contiguous TP slice")


def residual_keys(source_layer, full_keys, rank):
    """Layer 0 enters replicated; all later block entries are the local EP slice."""
    if source_layer == 0:
        return full_keys
    half = len(full_keys) // 2
    return full_keys[rank * half:(rank + 1) * half]


@contextmanager
def scoped_method(obj, name, wrap):
    original = getattr(obj, name)
    if name in vars(obj):
        raise RuntimeError(f"unexpected owner of {name}")
    patched = wrap(original)
    setattr(obj, name, patched)
    try:
        yield
    finally:
        if getattr(obj, name) is not patched:
            raise RuntimeError(f"changed owner of {name}")
        delattr(obj, name)


@contextmanager
def check_rows(batch, source, target, owner, keys, rows, source_layer, observe=None, stages=None):
    """Prove the live residual and actual dispatch use that row layout."""
    from sglang.srt.layers.communicator import get_attn_tp_context

    actual = None

    def source_guard(native):
        @wraps(native)
        def run(hidden, residual, forward_batch, *args, **kwargs):
            if forward_batch is batch and source_layer != 0 and (
                residual is None
                or hidden.shape != (rows.total_input_rows, 2048)
                or residual.shape != hidden.shape
                or getattr(hidden, "_sglang_needs_allreduce_fusion", False)
            ):
                raise RuntimeError("source layer did not enter with its unfused local EP slice")
            out = native(hidden, residual, forward_batch, *args, **kwargs)
            if forward_batch is batch and (
                get_attn_tp_context().input_scattered
                or out[0].shape != (len(keys), 2048)
                or out[1].shape != (rows.total_input_rows, 2048)
                or (source_layer == 0 and
                    (residual is not None or out[1].data_ptr() != hidden.data_ptr()))
            ):
                raise RuntimeError(
                    "source did not return the qualified unnormalized block-entry residual"
                )
            return out

        return run

    def mlp_guard(native):
        @wraps(native)
        def run(hidden, residual, forward_batch, *args, **kwargs):
            nonlocal actual
            out = native(hidden, residual, forward_batch, *args, **kwargs)
            if forward_batch is batch:
                if actual is not None or out[0].shape != (len(keys) // 2, 2048):
                    raise RuntimeError("target MLP did not receive its EP source slice")
                actual = out[0]
            return out

        return run

    def target_entry(native):
        @wraps(native)
        def run(hidden, residual, forward_batch, *args, **kwargs):
            out = native(hidden, residual, forward_batch, *args, **kwargs)
            if forward_batch is batch:
                stages.take("entry_1", out[1])
            return out
        return run

    def dispatch_guard(_, args, kwargs):
        h = kwargs.get("hidden_states", args[0] if args else None)
        topk = kwargs.get("topk_output", args[1] if len(args) > 1 else None)
        if actual is None or h.data_ptr() != actual.data_ptr():
            raise RuntimeError("target dispatcher consumed a different row view")
        expected = len(rows.indices)
        ids = topk.topk_ids
        if observe is not None:
            observe.true_route(ids, expected)
        if (
            ids.shape != (len(keys) // 2, 8)
            or ids[:expected].lt(0).any().item()
            or ids[expected:].ge(0).any().item()
        ):
            raise RuntimeError("actual dispatcher mask disagrees with the source rows")

    with ExitStack() as cleanup:
        cleanup.enter_context(
            scoped_method(
                source, "prepare_attn_and_capture_last_layer_outputs", source_guard
            )
        )
        cleanup.enter_context(scoped_method(target, "prepare_mlp", mlp_guard))
        if stages is not None:
            cleanup.enter_context(scoped_method(
                target, "prepare_attn_and_capture_last_layer_outputs", target_entry
            ))
        cleanup.callback(
            owner.register_forward_pre_hook(dispatch_guard, with_kwargs=True).remove
        )
        yield


@contextmanager
def observe_source(install, source, bridge, batch, rows):
    detach = install(source, bridge=bridge, forward_batch=batch, rows=rows)
    passed = False
    try:
        yield
        passed = True
    finally:
        detach(require_fired=passed)


class LayerWork:
    """Own one layer's prediction, score, and FFN receipt for the current batch."""

    def __init__(self, source, target, runtime, rows, learned, *, shadow, traced):
        self.source, self.target, self.runtime = source, target, runtime
        self.rows, self.learned = rows, learned
        self.layer = target.layer_id
        self.events, self.choices = [], []
        self.before = runtime.transfers
        self.trace = BatchEvidence(runtime, rows.rank) if traced else None
        self.shadow = ShadowTop8(learned) if shadow else None

    def on_decision(self, choice):
        self.choices.append((choice, self.runtime.last_placement["admission"]))

    def selection(self, policy, ready):
        return LayerSelection(policy, self.on_decision, ready,
                              self.trace.placement if self.trace else None)

    def finish(self, batch, case, input_ids=None, stages=None, expert_stages=None, out=None):
        predict = case["predict"]
        rows, rt, events = self.rows, self.runtime, self.events
        if len(self.choices) != 1:
            raise RuntimeError(f"expected one real Prefill placement decision at L{self.layer}")
        choice, admission = self.choices[0]
        uses_prefetch = admission["uses_prefetch"]
        predicted = [e for e in events if e["stage"] == "predicted_placement"]
        submissions = [e for e in events if e["stage"] == "spec_weight_submit"]
        lookup = [e for e in events if e["stage"] == "real_lookup"]
        fence = [e for e in events if e["stage"] == "consumer_fence"]
        if (len(predicted) != int(predict) or (predict and (
                predicted[0]["tokens"] != len(rows.indices) or
                predicted[0]["target"] != self.layer))):
            raise RuntimeError("predictor did not consume the qualified layer and rows")
        if (len(submissions) > 1 or len(lookup) != len(submissions) or len(fence) != len(submissions)
                or (submissions and (
                    not submissions[0]["key"] == lookup[0]["key"] == fence[0]["key"]
                    or uses_prefetch != (lookup[0]["result"] == "hit") or uses_prefetch != fence[0]["hit"]
                )) or (uses_prefetch and not submissions)):
            raise RuntimeError("real copy and consuming FFN did not join")
        wanted = choice.planned_rows if choice.destination == rows.rank else 0
        observed = sum(rt.ffn.counts[rt.home:])
        if wanted != observed or self.before != rt.transfers:
            raise RuntimeError("actual FFN slot rows or demand copies disagreed")
        if self.shadow:
            if choice.decision != HOME or observed or events or rt.predictor_replica is not None:
                raise RuntimeError("accuracy run was not an isolated shadow evaluation")
            result = self.shadow.finish(rows, input_ids, case["index"])
            if stages is not None:
                stages.finish(out, self.shadow.actual, expert_stages)
            return "R277AB_QWEN_ACCURACY ", result
        row = dict(
            batch=rows.key, rank=rows.rank, requests=batch.batch_size, input_rows=len(rows.indices),
            source_layer=self.layer - 1, target_layer=self.layer,
            policy=case["policy"], prediction=predict,
            checkpoint=self.learned.checkpoint_sha256 if predict else None,
            decision=choice.decision, candidates=choice.candidate_count,
            winner_source=("home" if choice.decision == HOME else
                           "current_prediction" if uses_prefetch else "resident"),
            expert=choice.expert, slot=choice.slot, destination=choice.destination,
            planned_rows=choice.planned_rows, observed_rows=observed, hit=uses_prefetch,
            bytes=sum(e["source_global_bytes"] for e in submissions),
            tx=submissions[0]["key"] if submissions else None,
            real_demand_copies=rt.transfers - self.before,
            prefetch_ready_at_scoring=admission["prefetch_ready"],
        )
        if self.trace:
            row.update(self.trace.finalize(rows, predict), events=events)
        return ("R277AB_QWEN_BATCH " if self.trace else "R277AB_QWEN_DECISION "), row


def install(control: Path) -> None:
    """Use SGLang's actual eager scheduler batches; the switch defaults to off."""
    import torch
    import torch.distributed as dist
    from probeep_runtime.musa_prefill import HighThroughputExpertRuntime
    from probeep_runtime.qwen_bf16_scope import TargetBinding, eager_targets
    from probeep_runtime.qwen_learned_bridge import (
        PredictionBridge, QualifiedRows, install_one_batch, load_real_predictor,
    )
    from sglang.srt.distributed.parallel_state import get_tp_group
    from sglang.srt.layers.communicator import LayerCommunicator
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM

    if control.parent.parent != Path("/out") or any(
        sha256(Path(getsourcefile(kind)).read_bytes()).hexdigest() != expected
        for kind, expected in (
            (ModelRunner, RUNNER_SHA),
            (LayerCommunicator, COMM_SRC),
            (Qwen3MoeForCausalLM, QWEN_SRC),
        )
    ):
        raise RuntimeError("unqualified serving stack or control path")
    active = ContextVar("r277ab_qwen_layer_placements", default={})
    bind_placement(HighThroughputExpertRuntime, lambda rt: active.get().get(rt))
    native = ModelRunner.forward_extend
    sequence = count()
    learned, bridges = {}, {}
    prepared = WeakSet()

    @wraps(native)
    def extend(runner, batch, *args, **kwargs):
        case = json.loads(control.read_text())
        if case["mode"] == "warmup" or batch.forward_mode.name != "EXTEND":
            return native(runner, batch, *args, **kwargs)
        if (case["mode"] != "paired" or type(case["predict"]) is not bool or
                type(case["trace"]) is not bool):
            raise RuntimeError("invalid private Qwen case")
        predict, traced = case["predict"], case["trace"]
        shadow = case.get("accuracy_probe", False)
        first_pair = case.get("first_pair_only", False)
        stage_probe = case.get("gate_stages", False)
        expert_probe = case.get("expert_stages", False)
        if (type(shadow) is not bool or (shadow and (predict or traced)) or
                type(first_pair) is not bool or (first_pair and not shadow)
                or type(stage_probe) is not bool or (stage_probe and not first_pair)
                or type(expert_probe) is not bool or (expert_probe and not stage_probe)):
            raise RuntimeError("first-pair and stage probes are shadow-only diagnostics")
        group = get_tp_group().cpu_group
        rank = dist.get_rank(group)
        step = next(sequence)
        key, error = None, None
        targets = (1,) if first_pair else TARGETS
        qualified = []
        src_rt = None
        try:
            key, keys, groups = qualify_batch(batch, step)
            if shadow and (type(case["index"]) is not int or type(case["tokens"]) is not int
                           or batch.batch_size != 1
                           or list(batch.extend_prefix_lens_cpu) != [0]
                           or sum(map(len, groups)) != case["tokens"]):
                raise ValueError("accuracy probe requires one complete, uncached captured prompt")
            layers = runner.model.model.layers
            if (runner.model.attn_cp_size != 1 or len(layers) != len(TARGETS) + 1 or
                    tuple(l.layer_id for l in layers) != (0, *TARGETS)):
                raise ValueError("requires the whole 48-layer Qwen model in one EP2 stage")
            for layer in targets:
                src, dst = layers[layer - 1], layers[layer]
                expert = dst.mlp.experts
                lookup = expert.forward_impl._predictor_bf16_lookup
                rt = lookup(expert)
                check_communicator(dst.layer_communicator, rank)
                source_mode = src.layer_communicator.layer_scatter_modes.layer_input_mode.name
                if source_mode != ("TP_ATTN_FULL" if layer == 1 else "SCATTERED"):
                    raise ValueError(f"unexpected residual ownership at source L{layer - 1}")
                if (rt is None or (rt.rank, rt.world, rt.home, rt.slots, rt.diagnostic_layer)
                        != (rank, 2, 64, 80, layer) or rt.predictor_replica is not None
                        or getattr(rt, "_predictor_quarantined", False)):
                    raise ValueError(f"target runtime at L{layer} not warmed and idle")
                rows = QualifiedRows.from_maps(
                    key=key, rank=rank, residual_keys=residual_keys(layer - 1, keys, rank),
                    gate_keys_by_ep=groups,
                )
                qualified.append((src, dst, rt, rows))
            if len({id(x[2]) for x in qualified}) != len(targets):
                raise ValueError("two target layers share one runtime")
            if expert_probe:
                src_rt = lookup(layers[0].mlp.experts)
                if src_rt is None or src_rt.predictor_replica is not None:
                    raise ValueError("source runtime is missing or already armed")
        except (ValueError, TypeError, AttributeError, KeyError) as problem:
            error = f"{type(problem).__name__}: {problem}"
        proposal = (key, error, targets, case["policy"], case["limit_ns"], predict, traced,
                    case["index"] if shadow else None, stage_probe, expert_probe)
        agreement = _agree(dist, group, proposal)
        if error is not None or agreement != [proposal] * 2:
            raise RuntimeError(
                f"live ownership failed before issuing a copy: {agreement}"
            )

        policy = ResidentPolicy(case["policy"], case["limit_ns"])
        work, loaded = [], False
        for src, dst, rt, rows in qualified:
            layer = dst.layer_id
            if (predict or shadow) and layer not in learned:
                learned[layer] = load_real_predictor(PREDICTOR_ROOT, layer, rt.device)
                loaded = True
            if rt not in prepared:
                rt.cache.invalidate()
                prepared.add(rt)
            work.append(LayerWork(src, dst, rt, rows, learned.get(layer),
                                  shadow=shadow, traced=traced))
        if loaded:
            torch.musa.current_stream().synchronize()
        stages = GateStages(work[0].rows, case["index"]) if stage_probe else None
        expert_stages = ExpertStages(stages, dist, group) if expert_probe else None

        ready = (lambda ready: all(_agree(dist, group, ready))) if predict else None
        token = active.set({w.runtime: w.selection(policy, ready) for w in work})
        try:
            with ExitStack() as scopes:
                if predict:
                    scopes.enter_context(eager_targets(batch, key, [
                        TargetBinding(w.target.mlp.experts, w.runtime) for w in work
                    ]))
                for w in work:
                    src, dst, rt, rows = w.source, w.target, w.runtime, w.rows
                    if w.trace:
                        scopes.enter_context(w.trace.hooks(src, dst))
                    if stages is not None:
                        stages.gates(scopes, src, dst)
                    if expert_stages is not None:
                        scopes.enter_context(replace(src.layer_communicator, "prepare_mlp",
                                                     expert_stages.residual_hook))
                        scopes.enter_context(replace(src_rt, "forward",
                                                     lambda f: expert_stages.hook(f, src_rt)))
                    scopes.enter_context(check_rows(
                        batch, src.layer_communicator, dst.layer_communicator, dst.mlp.experts,
                        keys, rows, src.layer_id, w.trace or w.shadow, stages))
                    bridge = w.shadow
                    if predict:
                        capacity = len(keys) // 2
                        bridge = bridges.get(w.layer)
                        if bridge is None or bridge.capacity < capacity:
                            bridge = bridges[w.layer] = PredictionBridge(
                                w.learned, rt, source_capacity=capacity, metadata_group=rt.metadata,
                            )
                        if bridge.target_runtime is not rt:
                            raise RuntimeError("predictor scratch has a different runtime")
                        bridge.emit = w.events.append
                        rt.enable_prediction(w.layer, emit=w.events.append)
                    if bridge:
                        scopes.enter_context(observe_source(install_one_batch, src, bridge, batch, rows))
                out = native(runner, batch, *args, **kwargs)
            input_ids = dict(zip(keys, batch.input_ids.tolist(), strict=True)) if shadow else None
            for w in work:
                tag, record = w.finish(batch, case, input_ids, stages, expert_stages, control.parent)
                print(tag + json.dumps(record, separators=(",", ":")), flush=True)
            return out
        finally:
            active.reset(token)
            for w in work:
                rt = w.runtime
                if rt.predictor_replica is not None and rt.predictor_replica.ticket is None:
                    rt.predictor_replica = None

    ModelRunner.forward_extend = extend
