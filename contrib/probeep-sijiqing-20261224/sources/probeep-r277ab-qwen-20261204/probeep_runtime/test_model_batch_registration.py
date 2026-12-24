"""Actual root registration/cold-state contract with CPU model fixtures."""
import ast
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from probeep_runtime.placement_reuse import (BatchPlacementRegistry, BatchPlacementManifest,
    BatchPlacementCertificate, current_batch_placement_execution,
    install_model_runner_batch_registration, normal_root_shape_key)
from probeep_runtime.test_batch_freeze import fixture as bank_fixture

SOURCE = Path(__file__).with_name("sglang_prefill.py")
TREE = ast.parse(SOURCE.read_text())
NAMES = {"install_normal_model_batch_registration", "note_normal_forward_batch",
         "_NormalRootForward", "current_normal_root_forward", "normal_root_forward_scope",
         "install_normal_forward_batch_epoch", "_normal_explicit_batch_identity"}

class Padding(IntEnum):
    MAX_LEN = 1

class Moe(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer_id = layer


def make_runtime():
    runtime = bank_fixture()[0]
    runtime._normal_cross_server_active = True
    runtime.weight_ipc = runtime.gpu_replica_cache = None
    return runtime


def loaded_model(states, namespace, partial=False):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Moe(1), Moe(4), Moe(9)])
            self.calls = []
        def forward(self, ids, positions, batch):
            # Same existing notification that attention would make; root has
            # already pinned this object, so it must not increment twice.
            identity = namespace["note_normal_forward_batch"](batch)
            context = current_batch_placement_execution()
            decisions = []
            for layer in self.layers:
                runtime = states.get(layer)
                if runtime is None and not (partial and layer.layer_id == 4 and context is None):
                    runtime = make_runtime()
                    runtime.metadata = namespace["group"].device_group
                    runtime.reuse_metadata = namespace["group"].cpu_group
                    states[layer] = runtime
                if context is None:
                    if runtime is not None:
                        runtime.tokens = ids.shape[0]
                    decisions.append("legacy")
                else:
                    options = context.runtime_options(runtime, batch_id=identity, layer_id=layer.layer_id)
                    decisions.append(options["normal_reuse_certificate"].consume(runtime,
                        batch_id=identity, layer_id=layer.layer_id, weight_version=3,
                        input_shape=(ids.shape[0], 128, 2)))
            self.calls.append((identity, decisions))
            return decisions
    return Model()


def setup(monkeypatch, partial=False):
    states, namespace = {}, {}
    namespace.update(torch=torch, os=os, _normal_forward_batch_ref=None, _normal_forward_batch_epoch=0,
        _normal_root_generation_epoch=0,
        _normal_root_forward_context=ContextVar("test_normal_root_forward", default=None),
        dataclass=dataclass, contextmanager=contextmanager,
        BatchPlacementRegistry=BatchPlacementRegistry, normal_root_shape_key=normal_root_shape_key,
        install_model_runner_batch_registration=install_model_runner_batch_registration)
    nodes = [n for n in TREE.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in NAMES]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace)
    group = SimpleNamespace(device_group=object(), cpu_group=object())
    namespace["group"] = group
    monkeypatch.setattr(torch.distributed, "get_backend", lambda g: "gloo")
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda g: [0, 1])
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    mode = {"extend": True, "capture": False, "arm": "probeep"}
    class Runner:
        def __init__(self):
            self.ps = SimpleNamespace(pp_size=1)
            self.server_args = SimpleNamespace(attn_cp_size=1, enable_two_batch_overlap=False,
                enable_single_batch_overlap=False, cpu_offload_gb=0, enable_memory_saver=False,
                elastic_ep_backend=None, enable_eplb=False)
            self.spec_algorithm = SimpleNamespace(is_speculative=lambda: False)
            self.is_draft_worker = False
        def initialize(self):
            self.model = loaded_model(states, namespace, partial)
            self.transformed = True
            return "initialized"
    namespace["install_normal_model_batch_registration"](states, Moe,
        is_extend=lambda: mode["extend"], graph_active=lambda: mode["capture"],
        arm_for_batch=lambda identity: mode["arm"], runner_type=Runner, group_provider=lambda: group)
    runner = Runner()
    assert runner.initialize() == "initialized" and runner.transformed
    assert runner._probeep_batch_registry.manifest.layers == (1, 4, 9)
    return runner, states, mode, namespace


def batch(n=8, counts=None):
    return (torch.zeros(n, dtype=torch.int64), torch.arange(n),
            SimpleNamespace(global_num_tokens_cpu=[n, n] if counts is None else counts,
                            dp_padding_mode=Padding.MAX_LEN))


def test_registration_then_cold_warm_and_shape_change(monkeypatch):
    runner, states, mode, namespace = setup(monkeypatch)
    registry = runner._probeep_batch_registry
    assert not states
    assert runner.model.forward(*batch()) == ["legacy"] * 3
    assert registry.last_flags == (False, False, False)
    assert runner.model.forward(*batch()) == [True] * 3
    assert registry.certified_batches == 1 and registry.last_execution.state == "finished"
    assert runner.model.calls[-1][0] == namespace["_normal_forward_batch_epoch"]
    assert runner.model.forward(*batch(10)) == ["legacy"] * 3
    assert registry.last_flags == (False, False, False)
    assert runner.model.forward(*batch(10)) == [True] * 3
    assert registry.legacy_batches == 2 and registry.certified_batches == 2
    assert all(runtime.cache._batch_freeze is None for runtime in states.values())


def test_partial_cold_layer_uniformly_uses_planner_and_binds_new_runtime(monkeypatch):
    runner, states, _, _ = setup(monkeypatch, partial=True)
    assert runner.model.forward(*batch()) == ["legacy"] * 3
    assert len(states) == 2
    assert runner.model.forward(*batch()) == [True, False, True]
    assert len(states) == 3
    assert runner.model.forward(*batch()) == [True, True, True]
    assert current_batch_placement_execution() is None


@pytest.mark.parametrize("reason", ["capture", "decode", "official_arm"])
def test_original_graph_decode_and_A_arm_do_not_enter_batch_vote(monkeypatch, reason):
    runner, _, mode, _ = setup(monkeypatch)
    if reason == "capture": mode["capture"] = True
    if reason == "decode": mode["extend"] = False
    if reason == "official_arm": mode["arm"] = "deepep"
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: pytest.fail("excluded mode entered vote"))
    assert runner.model.forward(*batch()) == ["legacy"] * 3
    assert runner._probeep_batch_registry.legacy_batches == 0


def test_global_extend_not_local_idle_mode_controls_registration(monkeypatch):
    runner, _, _, _ = setup(monkeypatch)
    args = batch()
    args[2].forward_mode = SimpleNamespace(is_extend=lambda: False, is_idle=lambda: True)
    assert runner.model.forward(*args) == ["legacy"] * 3
    assert runner._probeep_batch_registry.legacy_batches == 1
    assert runner.model.forward(*batch()) == [True] * 3


def test_unknown_host_geometry_uses_uniform_old_path_without_tensor_read(monkeypatch):
    runner, _, _, _ = setup(monkeypatch)
    args = batch(counts=torch.tensor([8, 8]))
    assert normal_root_shape_key(*args) is None
    assert runner.model.forward(*args) == ["legacy"] * 3
    assert runner.model.forward(*batch(counts=torch.tensor([8, 8]))) == ["legacy"] * 3
    assert runner._probeep_batch_registry.certified_batches == 0


def test_missing_runtime_is_valid_only_for_a_globally_vetoed_slot(monkeypatch):
    manifest = BatchPlacementManifest((1, 4), "data", "control", (0, 1))
    certificate = BatchPlacementCertificate(manifest, (None, None))
    assert certificate.prepare(17)[:, 0].tolist() == [0, 0]
    monkeypatch.setattr(torch.distributed, "get_backend", lambda g: "gloo")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    assert certificate.vote(manifest.control_group) == (False, False)
    runtime = make_runtime()
    assert certificate.consume(runtime, batch_id=17, layer_id=1, weight_version=3,
                               input_shape=(8, 128, 2)) is False
    assert certificate.consume(make_runtime(), batch_id=17, layer_id=4, weight_version=3,
                               input_shape=(8, 128, 2)) is False
    certificate.finish()


def test_wrong_existing_runtime_cannot_be_replaced_even_when_vetoed(monkeypatch):
    runtime = make_runtime()
    manifest = BatchPlacementManifest((1,), "data", "control", (0, 1))
    certificate = BatchPlacementCertificate(manifest, (runtime,))
    certificate.prepare(17, eligibility=(False,))
    monkeypatch.setattr(torch.distributed, "get_backend", lambda g: "gloo")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    certificate.vote(manifest.control_group)
    with pytest.raises(RuntimeError, match="runtime"):
        certificate.consume(make_runtime(), batch_id=17, layer_id=1, weight_version=3, input_shape=(8, 128, 2))
    certificate.release()


def test_failure_does_not_publish_root_shape_history(monkeypatch):
    runner, _, _, _ = setup(monkeypatch)
    registry = runner._probeep_batch_registry
    with pytest.raises(ValueError, match="root failed"):
        registry.run(10, lambda: (_ for _ in ()).throw(ValueError("root failed")), shape_key=("unknown",))
    assert registry.last_shape_key is None


@pytest.mark.parametrize("enabled,variant,fp8,interval,expected", [
    (False, "probeep", True, "4", "off"), (True, "probeep", True, "4", "on"),
    (True, "deepep", True, "4", "reject"), (True, "probeep", False, "4", "reject"),
    (True, "probeep", True, "1", "reject")])
def test_actual_install_flag_is_default_off_and_declares_scope(enabled, variant, fp8, interval, expected):
    install = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "install")
    node = next(n for n in install.body if isinstance(n, ast.If)
                and "PROBEEP_NORMAL_BATCH_CERTIFICATE" in ast.unparse(n.test))
    called, observed = [], []
    namespace = dict(os=SimpleNamespace(environ={"PROBEEP_NORMAL_BATCH_CERTIFICATE": "1" if enabled else "0",
        "PROBEEP_MUSA_REPLAN_INTERVAL": interval}), variant=variant, fp8_mode=fp8,
        verify=False, finite_only=False, natural_safe_fallback=False, prefetch_requested=False,
        states={}, DeepEPMoE=Moe, get_is_extend_in_batch=lambda: True,
        _normal_graph_capture_active=lambda: False, benchmark_toggle=None,
        install_normal_model_batch_registration=lambda *a, **kw: called.append((a, kw)),
        install_normal_forward_batch_epoch=lambda **kw: observed.append(kw))
    code = compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec")
    if expected == "reject":
        with pytest.raises(ValueError, match="stable FP8"):
            exec(code, namespace)
    else:
        exec(code, namespace)
    assert len(called) == (1 if expected == "on" else 0)
    assert bool(observed) is (expected == "off" and variant == "probeep" and fp8)


@pytest.mark.parametrize("field,value", [("_normal_cross_server_active", False),
    ("weight_ipc", object()), ("gpu_replica_cache", object()),
    ("metadata", object()), ("reuse_metadata", object())])
def test_nonstatic_or_imported_plane_does_not_receive_certificate(monkeypatch, field, value):
    runner, states, _, _ = setup(monkeypatch)
    assert runner.model.forward(*batch()) == ["legacy"] * 3
    runtime = states[runner.model.layers[1]]
    setattr(runtime, field, value)
    assert runner.model.forward(*batch()) == [True, False, True]
    assert runtime.cache._batch_freeze is None


def test_control_failure_poison_prevents_silent_legacy_retry(monkeypatch):
    runner, states, _, _ = setup(monkeypatch)
    registry = runner._probeep_batch_registry
    def failed(*args, **kwargs):
        raise RuntimeError("control failed")
    monkeypatch.setattr(torch.distributed, "all_reduce", failed)
    with pytest.raises(RuntimeError, match="control failed"):
        runner.model.forward(*batch())
    assert not states and registry.failed
    assert registry.legacy_batches == registry.certified_batches == 0
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: pytest.fail("poisoned registry retried"))
    with pytest.raises(RuntimeError, match="failed or pinned"):
        runner.model.forward(*batch())


def test_invalid_eligibility_mask_cannot_capture_a_bank():
    manifest = BatchPlacementManifest((1,), "data", "control", (0, 1))
    certificate = BatchPlacementCertificate(manifest, (make_runtime(),))
    with pytest.raises(ValueError, match="host bool"):
        certificate.prepare(17, eligibility=(torch.tensor(True),))
    assert certificate.state == "new" and certificate.held == []


def test_duplicate_registration_and_missing_model_are_explicit_errors():
    class Runner:
        def initialize(self): return 123
    install_model_runner_batch_registration(Runner, lambda runner: None)
    with pytest.raises(RuntimeError, match="already installed"):
        install_model_runner_batch_registration(Runner, lambda runner: None)
    with pytest.raises(RuntimeError, match="loaded root"):
        Runner().initialize()


def observer_namespace():
    namespace = dict(torch=torch, os=os, dataclass=dataclass, contextmanager=contextmanager,
        _normal_forward_batch_ref=None, _normal_forward_batch_epoch=0,
        _normal_root_generation_epoch=0,
        _normal_root_forward_context=ContextVar("observer_test_root", default=None),
        install_model_runner_batch_registration=install_model_runner_batch_registration)
    nodes = [node for node in TREE.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
             and node.name in NAMES]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace


def install_observer(namespace, body, mode):
    class Runner:
        def initialize(self):
            self.model = SimpleNamespace(forward=body)
    namespace["install_normal_forward_batch_epoch"](
        is_extend=lambda: mode["normal"], graph_active=lambda: mode["graph"], runner_type=Runner)
    runner = Runner()
    runner.initialize()
    return runner


def test_same_forward_batch_object_gets_a_fresh_generation_in_certificate_mode(monkeypatch):
    runner, _, _, namespace = setup(monkeypatch)
    args = batch()
    assert runner.model.forward(*args) == ["legacy"] * 3
    assert runner.model.forward(*args) == [True] * 3
    assert [identity for identity, _ in runner.model.calls] == [1, 2]
    assert namespace["current_normal_root_forward"]() is None


def test_real_observer_same_object_root_generation_and_attention_notifications():
    namespace = observer_namespace()
    mode = {"normal": True, "graph": False}
    records = []
    root_batch = SimpleNamespace()

    def body(ids, positions, batch):
        root = namespace["current_normal_root_forward"]()
        assert root.forward_batch is root_batch
        notes = [namespace["note_normal_forward_batch"](SimpleNamespace()) for _ in range(3)]
        assert namespace["_normal_forward_batch_ref"] is root_batch
        records.append((root.generation, notes))
        return "original-result"

    runner = install_observer(namespace, body, mode)
    assert runner.model.forward(None, None, root_batch) == "original-result"
    assert runner.model.forward(None, None, root_batch) == "original-result"
    assert records == [(1, [1, 1, 1]), (2, [2, 2, 2])]
    assert namespace["current_normal_root_forward"]() is None


def test_idle_root_can_claim_normal_generation_after_padding_but_decode_cannot():
    namespace = observer_namespace()
    mode = {"normal": False, "graph": False}
    observations = []

    def body(ids, positions, batch):
        root = namespace["current_normal_root_forward"]()
        assert root is not None and root.generation is None
        namespace["note_normal_forward_batch"](SimpleNamespace())
        if getattr(batch, "normal_after_padding", False):
            mode["normal"] = True
            # Same claim the adapter performs only after the global normal-EP
            # predicate and dispatcher type have been established.
            root.begin_normal()
            namespace["note_normal_forward_batch"](batch)
        observations.append(root.generation)

    runner = install_observer(namespace, body, mode)
    runner.model.forward(None, None, SimpleNamespace())
    assert namespace["_normal_root_generation_epoch"] == 0
    runner.model.forward(None, None, SimpleNamespace(normal_after_padding=True, forward_mode="IDLE"))
    assert observations == [None, 1]
    assert namespace["current_normal_root_forward"]() is None


@pytest.mark.parametrize("raises", [False, True])
def test_root_scope_is_cleared_after_return_or_exception(raises):
    namespace = observer_namespace()
    mode = {"normal": True, "graph": False}
    def body(*args):
        assert namespace["current_normal_root_forward"]().generation == 1
        if raises:
            raise ValueError("model failure")
        return "value"
    runner = install_observer(namespace, body, mode)
    if raises:
        with pytest.raises(ValueError, match="model failure"):
            runner.model.forward(None, None, SimpleNamespace())
    else:
        assert runner.model.forward(None, None, SimpleNamespace()) == "value"
    assert namespace["current_normal_root_forward"]() is None
    with namespace["normal_root_forward_scope"](SimpleNamespace()) as root:
        assert root.begin_normal() == 2
        with pytest.raises(RuntimeError, match="cannot be nested"):
            with namespace["normal_root_forward_scope"](SimpleNamespace()):
                pass
    assert namespace["current_normal_root_forward"]() is None


def test_graph_root_never_claims_or_exposes_a_normal_generation():
    namespace = observer_namespace()
    mode = {"normal": True, "graph": True}
    def body(*args):
        assert namespace["current_normal_root_forward"]() is None
        return "graph-result"
    runner = install_observer(namespace, body, mode)
    assert runner.model.forward(None, None, SimpleNamespace()) == "graph-result"
    assert namespace["_normal_root_generation_epoch"] == 0


@pytest.mark.parametrize("explicit", [None, "caller-batch"])
def test_only_owned_normal_generation_can_supply_missing_batch_identity(explicit):
    namespace = observer_namespace()
    identify = namespace["_normal_explicit_batch_identity"]
    root_batch = SimpleNamespace(batch_id=explicit)
    namespace["note_normal_forward_batch"](root_batch)
    assert identify(SimpleNamespace(), torch.zeros(1), SimpleNamespace()) == explicit
    with namespace["normal_root_forward_scope"](root_batch) as root:
        root.begin_normal()
        namespace["note_normal_forward_batch"](root_batch)
        expected = explicit if explicit is not None else 1
        assert identify(SimpleNamespace(), torch.zeros(1), SimpleNamespace()) == expected
    assert identify(SimpleNamespace(), torch.zeros(1), SimpleNamespace()) == explicit


def test_normal_generation_count_ignores_unequal_decode_calls_with_idle_peers():
    peers = []
    for rank in range(16):
        namespace = observer_namespace()
        mode = {"normal": False, "graph": False}

        def body(ids, positions, batch, namespace=namespace, mode=mode):
            root = namespace["current_normal_root_forward"]()
            if getattr(batch, "normal_after_padding", False):
                mode["normal"] = True
                root.begin_normal()
                namespace["note_normal_forward_batch"](batch)
            return root.generation

        runner = install_observer(namespace, body, mode)
        # Different eager decode activity must not change the normal counter.
        for _ in range(rank % 3):
            assert runner.model.forward(None, None, SimpleNamespace()) is None
        peers.append((namespace, mode, runner, SimpleNamespace(normal_after_padding=True)))
    for expected in (1, 2):
        observed = []
        for rank, (namespace, mode, runner, batch) in enumerate(peers):
            mode["normal"] = rank < 4  # remaining DP peers enter as IDLE before padding
            observed.append(runner.model.forward(None, None, batch))
            assert namespace["current_normal_root_forward"]() is None
        assert observed == [expected] * 16
