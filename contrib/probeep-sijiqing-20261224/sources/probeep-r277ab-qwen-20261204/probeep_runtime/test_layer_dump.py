"""Diagnostic-off must not introduce tensor copies or fences on official A."""
import ast
from pathlib import Path

import pytest
import torch

from probeep_runtime import layer_dump


@pytest.mark.parametrize("value", [None, "", "0", " 0 "])
def test_explicitly_disabled_dump_has_no_side_effects(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("PROBEEP_NORMAL_LAYER_DUMP", raising=False)
    else:
        monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP", value)
    assert layer_dump.enabled() is False


@pytest.mark.parametrize("value", ["/tmp/probeep-g4", "relative-trace", "1"])
def test_explicit_dump_path_is_preserved(monkeypatch, value):
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP", value)
    assert layer_dump.enabled() is True
    assert layer_dump._config()[0] == value


def test_actual_official_dump_block_cannot_touch_tensors_when_zero(monkeypatch):
    source = Path(__file__).with_name("sglang_prefill.py")
    tree = ast.parse(source.read_text())
    install = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "install")
    node = next(n for n in install.body if isinstance(n, ast.If)
                and isinstance(n.test, ast.Call) and isinstance(n.test.func, ast.Attribute)
                and isinstance(n.test.func.value, ast.Name) and n.test.func.value.id == "layer_dump"
                and n.test.func.attr == "enabled")
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP", "0")
    monkeypatch.setattr(layer_dump, "_config", lambda: pytest.fail("disabled diagnostic read config"))
    monkeypatch.setattr(layer_dump, "digest_of", lambda *a, **kw: pytest.fail("disabled diagnostic copied tensors"))
    monkeypatch.setattr(layer_dump, "dump", lambda *a, **kw: pytest.fail("disabled diagnostic wrote tensors"))
    monkeypatch.setattr(layer_dump, "capture_official_call", lambda *a, **kw: pytest.fail("disabled diagnostic captured tensors"))
    original = object()
    namespace = {"layer_dump": layer_dump, "run_official": original}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    assert namespace["run_official"] is original


def fixture(monkeypatch, tmp_path):
    import torch
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP", str(tmp_path))
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_MIN_TOKENS", "1")
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_TOKENS", "2")
    source = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    ids = torch.arange(8, dtype=torch.int64).reshape(4, 2)
    gates = torch.arange(8, dtype=torch.float32).reshape(4, 2) / 8
    return source, ids, gates


def metadata(variant="deepep", batch=17):
    return {"variant": variant, "rank": 3, "layer": 4, "batch": batch, "mode": "fp8"}


def test_symmetric_capture_preserves_inputs_before_original_mutation(monkeypatch, tmp_path):
    import torch
    source, ids, gates = fixture(monkeypatch, tmp_path)
    before = [v.clone() for v in (source, ids, gates)]
    result = source + 10
    calls = []
    def invoke():
        calls.append(True)
        source.fill_(-1); ids.fill_(-1); gates.fill_(-1)
        return result
    output = layer_dump.capture_official_call(invoke, source, ids, gates,
        metadata=metadata, capture_active=lambda: False)
    assert output is result and calls == [True]
    records = list((tmp_path / "official" / "rank3").glob("*.pt"))
    assert len(records) == 1
    record = layer_dump.load(records[0])
    for name, value in zip(("input_values", "topk_ids", "topk_weights"), before):
        torch.testing.assert_close(record[name], value[-2:], rtol=0, atol=0)
    torch.testing.assert_close(record["values"], result[-2:], rtol=0, atol=0)
    assert record["row_start"] == 2 and record["row_end"] == 4
    assert record["hash_scope"] == "sample_rows_only" and record["boundary"] == "official_call"
    result.fill_(0)
    assert bool((record["values"] != 0).all())


@pytest.mark.parametrize("case", ["off", "graph", "small", "quota", "duplicate"])
def test_skips_never_copy_tensors_and_invoke_once(monkeypatch, tmp_path, case):
    from types import SimpleNamespace
    if case in ("quota", "duplicate"):
        source, ids, gates = fixture(monkeypatch, tmp_path)
        monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_MAX", "1")
        layer_dump.capture_official_call(lambda: source, source, ids, gates,
            metadata=metadata, capture_active=lambda: False)
    else:
        monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP", "0" if case == "off" else str(tmp_path))
    class NoTensorAccess:
        shape = (4, 3)
        def __getattr__(self, name):
            pytest.fail("skipped trace touched tensor: " + name)
    calls = []
    marker = object()
    def invoke():
        calls.append(True)
        return marker
    def info():
        if case in ("off", "graph", "small"):
            pytest.fail("skipped trace read batch metadata")
        return metadata(batch=17 if case == "duplicate" else 18)
    value = layer_dump.capture_official_call(invoke, NoTensorAccess(), None, None,
        metadata=info, capture_active=lambda: case == "graph")
    assert value is marker and calls == [True]


def test_peer_rank_has_an_independent_bounded_quota(monkeypatch, tmp_path):
    source, ids, gates = fixture(monkeypatch, tmp_path)
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_MAX", "1")
    for rank in (3, 4):
        layer_dump.capture_official_call(lambda: source, source, ids, gates,
            metadata=lambda rank=rank: dict(metadata(), rank=rank), capture_active=lambda: False)
    assert len(list((tmp_path / "official" / "rank3").glob("*.pt"))) == 1
    assert len(list((tmp_path / "official" / "rank4").glob("*.pt"))) == 1


def test_compute_error_is_not_swallowed_or_written_as_complete(monkeypatch, tmp_path):
    source, ids, gates = fixture(monkeypatch, tmp_path)
    error = RuntimeError("original official failed")
    def invoke():
        raise error
    with pytest.raises(RuntimeError) as caught:
        layer_dump.capture_official_call(invoke, source, ids, gates,
            metadata=metadata, capture_active=lambda: False)
    assert caught.value is error
    assert list(tmp_path.rglob("*.pt")) == []


def test_trace_limit_is_hard_bounded_and_head_rows_are_aligned(monkeypatch, tmp_path):
    import torch
    source, ids, gates = fixture(monkeypatch, tmp_path)
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_TOKENS", "10000")
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_TAIL", "0")
    source = source.repeat(32, 1); ids = ids.repeat(32, 1); gates = gates.repeat(32, 1)
    layer_dump.capture_official_call(lambda: source, source, ids, gates,
        metadata=metadata, capture_active=lambda: False)
    record = layer_dump.load(next((tmp_path / "official" / "rank3").glob("*.pt")))
    assert record["tokens_dumped"] == 64 and record["row_start"] == 0
    torch.testing.assert_close(record["topk_ids"], ids[:64], rtol=0, atol=0)


def test_actual_shared_official_helper_captures_A_and_B_fallback_once(monkeypatch, tmp_path):
    import os
    import torch
    from types import SimpleNamespace
    source, ids, gates = fixture(monkeypatch, tmp_path)
    monkeypatch.delenv("PROBEEP_GRAPH_BACKEND_DECODE", raising=False)
    path = Path(__file__).with_name("sglang_prefill.py")
    install = next(n for n in ast.parse(path.read_text()).body
                   if isinstance(n, ast.FunctionDef) and n.name == "install")
    helper = next(n for n in install.body if isinstance(n, ast.FunctionDef) and n.name == "run_official")
    wrapper = next(n for n in install.body if isinstance(n, ast.If)
                   and ast.unparse(n.test) == "layer_dump.enabled()")
    arm = ["deepep"]
    batch = [17]
    calls = []
    def original(layer, values, topk):
        assert values is source and topk.topk_ids is ids and topk.topk_weights is gates
        calls.append(arm[0])
        return values + 10
    namespace = dict(os=os, torch=torch, layer_dump=layer_dump, original=original,
        current_batch_placement_execution=lambda: None,
        _normal_graph_capture_active=lambda: False, get_is_extend_in_batch=lambda: True,
        _normal_explicit_batch_identity=lambda *args: batch[0],
        benchmark_toggle=SimpleNamespace(current_arm_for_batch=lambda identity: arm[0]),
        variant="probeep", fp8_mode=True, dist=SimpleNamespace(get_rank=lambda: 3))
    exec(compile(ast.Module(body=[helper, wrapper], type_ignores=[]), str(path), "exec"), namespace)
    layer, topk = SimpleNamespace(layer_id=4), SimpleNamespace(topk_ids=ids, topk_weights=gates)
    a = namespace["run_official"](layer, source, topk)
    arm[0], batch[0] = "probeep", 18
    b = namespace["run_official"](layer, source, topk, agreed_gate=True, data_group=object(), batch_id=18)
    assert calls == ["deepep", "probeep"]
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    records = [layer_dump.load(p) for p in (tmp_path / "official" / "rank3").glob("*.pt")]
    assert {r["variant"] for r in records} == {"deepep", "probeep"}
    assert {r["batch"] for r in records} == {17, 18}
    for name in ("input_digest", "route_ids_digest", "route_weights_digest", "digest"):
        assert len({r[name] for r in records}) == 1


def capture_pair(monkeypatch, tmp_path, damage=None, layers=(1, 2)):
    source, ids, gates = fixture(monkeypatch, tmp_path)
    for variant, batch in (("deepep", 17), ("probeep", 18)):
        values = source.clone()
        for layer in layers:
            selected, weights = ids.clone(), gates.clone()
            changed = variant == "probeep" and layer == 1
            if changed and damage == "input": values += 1
            if changed and damage == "routing_ids": selected[-1, -1] += 1
            if changed and damage == "routing_weights": weights[-1, -1] += .125
            output = values + layer
            if changed and damage == "official_output": output[-1, -1] += .5
            if changed and damage == "nonfinite": values[-1, -1] = float("nan")
            layer_dump.capture_official_call(lambda output=output: output, values, selected, weights,
                metadata=lambda variant=variant, batch=batch, layer=layer: dict(
                    metadata(variant, batch), layer=layer), capture_active=lambda: False)
            values = output


@pytest.mark.parametrize("damage", [None, "input", "routing_ids", "routing_weights", "official_output"])
def test_comparator_reports_only_first_sampled_stage(monkeypatch, tmp_path, damage):
    capture_pair(monkeypatch, tmp_path, damage)
    result = layer_dump.compare_official_batches(tmp_path, rank=3, layers=(1, 2), left_batch=17, right_batch=18)
    assert result["complete"] and result["expected_layers"] == [1, 2]
    assert result["scope"] == "sampled_official_boundary_not_full_tensor_or_model_G2"
    assert "pass" not in result
    assert result["first_sampled_divergence"] == (None if damage is None else {"layer": 1, "stage": damage})


def test_missing_expected_layer_never_returns_a_partial_clean_prefix(monkeypatch, tmp_path):
    capture_pair(monkeypatch, tmp_path, layers=(1,))
    with pytest.raises(ValueError, match="incomplete"):
        layer_dump.compare_official_batches(tmp_path, rank=3, layers=(1, 2), left_batch=17, right_batch=18)


@pytest.mark.parametrize("field,value", [("row_start", 1), ("batch", 19), ("mode", "bf16"),
                                         ("tokens_dumped", 0), ("hash_scope", "unknown")])
def test_corrupt_or_unaligned_trace_is_not_comparable(monkeypatch, tmp_path, field, value):
    import torch
    capture_pair(monkeypatch, tmp_path)
    target = tmp_path / "official" / "rank3" / "probeep_rank3_layer1_batch18.pt"
    record = layer_dump.load(target)
    record[field] = value
    torch.save(record, target)
    with pytest.raises(ValueError):
        layer_dump.compare_official_batches(tmp_path, rank=3, layers=(1, 2), left_batch=17, right_batch=18)


def capture_three_boundaries(monkeypatch, tmp_path, damage=None):
    source, ids, gates = fixture(monkeypatch, tmp_path)
    for variant, batch in (("deepep", 17), ("probeep", 18)):
        values, selected, weights = source.clone(), ids.clone(), gates.clone()
        if variant == "probeep" and damage == "upstream":
            values[-1, -1] += 1
        def gate_and_official():
            if variant == "probeep":
                if damage == "gate_input": values[-1, -1] += 1
                if damage == "gate_ids": selected[-1, -1] += 1
                if damage == "gate_weights": weights[-1, -1] += .125
            def original():
                result = values + 10
                if variant == "probeep" and damage == "output": result[-1, -1] += .5
                return result
            return layer_dump.capture_official_call(original, values, selected, weights,
                metadata=lambda: metadata(variant, batch), capture_active=lambda: False)
        layer_dump.capture_adapter_call(gate_and_official, values, selected, weights,
            metadata=lambda: metadata(variant, batch), capture_active=lambda: False)
        assert layer_dump._adapter_entry.get() is None


@pytest.mark.parametrize("damage,stage", [(None, None), ("upstream", "adapter_input"),
    ("gate_input", "input"), ("gate_ids", "routing_ids"),
    ("gate_weights", "routing_weights"), ("output", "official_output")])
def test_three_boundaries_localize_only_the_sampled_first_change(monkeypatch, tmp_path, damage, stage):
    capture_three_boundaries(monkeypatch, tmp_path, damage)
    result = layer_dump.compare_official_batches(tmp_path, rank=3, layers=(4,),
        left_batch=17, right_batch=18, require_adapter_entry=True)
    assert result["first_sampled_divergence"] == (None if stage is None else {"layer": 4, "stage": stage})
    changes = result["layers"][0]["sampled_gate_boundary_changes"]
    assert not any(changes["deepep"].values())
    assert changes["probeep"]["input"] == (damage == "gate_input")
    assert changes["probeep"]["routing_ids"] == (damage == "gate_ids")
    assert changes["probeep"]["routing_weights"] == (damage == "gate_weights")


def test_official_only_trace_cannot_satisfy_three_boundary_gate(monkeypatch, tmp_path):
    capture_pair(monkeypatch, tmp_path, layers=(4,))
    with pytest.raises(ValueError, match="adapter entry"):
        layer_dump.compare_official_batches(tmp_path, rank=3, layers=(4,),
            left_batch=17, right_batch=18, require_adapter_entry=True)


def test_adapter_scope_restores_after_error_and_does_not_write_success(monkeypatch, tmp_path):
    source, ids, gates = fixture(monkeypatch, tmp_path)
    error = RuntimeError("gate failed before official")
    def original():
        assert layer_dump._adapter_entry.get() is not None
        raise error
    with pytest.raises(RuntimeError) as caught:
        layer_dump.capture_adapter_call(original, source, ids, gates,
            metadata=metadata, capture_active=lambda: False)
    assert caught.value is error and layer_dump._adapter_entry.get() is None
    assert list(tmp_path.rglob("*.pt")) == []


def test_different_official_identity_cannot_use_adapter_snapshot(monkeypatch, tmp_path):
    source, ids, gates = fixture(monkeypatch, tmp_path)
    calls = []
    def gate():
        return layer_dump.capture_official_call(lambda: calls.append(True), source, ids, gates,
            metadata=lambda: metadata(batch=18), capture_active=lambda: False)
    with pytest.raises(RuntimeError, match="identity"):
        layer_dump.capture_adapter_call(gate, source, ids, gates,
            metadata=metadata, capture_active=lambda: False)
    assert calls == [] and layer_dump._adapter_entry.get() is None


def test_actual_adapter_wrapper_keeps_pre_gate_data(monkeypatch, tmp_path):
    import os
    import torch
    from types import SimpleNamespace
    source, ids, gates = fixture(monkeypatch, tmp_path)
    monkeypatch.delenv("PROBEEP_GRAPH_BACKEND_DECODE", raising=False)
    path = Path(__file__).with_name("sglang_prefill.py")
    install = next(n for n in ast.parse(path.read_text()).body
                   if isinstance(n, ast.FunctionDef) and n.name == "install")
    helper = next(n for n in install.body if isinstance(n, ast.FunctionDef) and n.name == "run_official")
    wrappers = [n for n in install.body if isinstance(n, ast.If)
                and ast.unparse(n.test) == "layer_dump.enabled()"]
    assert len(wrappers) == 2
    namespace = dict(os=os, torch=torch, layer_dump=layer_dump,
        original=lambda layer, values, topk: values + 10,
        current_batch_placement_execution=lambda: None,
        _normal_graph_capture_active=lambda: False, get_is_extend_in_batch=lambda: True,
        _normal_explicit_batch_identity=lambda *a: 17,
        benchmark_toggle=None, variant="probeep", fp8_mode=True,
        dist=SimpleNamespace(get_rank=lambda: 3))
    exec(compile(ast.Module(body=[helper, wrappers[0]], type_ignores=[]), str(path), "exec"), namespace)
    before = source.clone()
    def gate(layer, values, topk):
        values[-1, -1] += 1
        return namespace["run_official"](layer, values, topk, batch_id=17)
    namespace["forward"] = gate
    exec(compile(ast.Module(body=[wrappers[1]], type_ignores=[]), str(path), "exec"), namespace)
    namespace["forward"](SimpleNamespace(layer_id=4), source, SimpleNamespace(topk_ids=ids, topk_weights=gates))
    record = layer_dump.load(next((tmp_path / "official" / "rank3").glob("*.pt")))
    torch.testing.assert_close(record["adapter_input_values"], before[-2:], rtol=0, atol=0)
    assert record["adapter_entry_captured"]
    assert record["input_values"][-1, -1] == record["adapter_input_values"][-1, -1] + 1


def test_both_wrappers_remain_uninstalled_when_diagnostics_zero(monkeypatch):
    path = Path(__file__).with_name("sglang_prefill.py")
    install = next(n for n in ast.parse(path.read_text()).body
                   if isinstance(n, ast.FunctionDef) and n.name == "install")
    wrappers = [n for n in install.body if isinstance(n, ast.If)
                and ast.unparse(n.test) == "layer_dump.enabled()"]
    assert len(wrappers) == 2
    first, second = object(), object()
    namespace = dict(layer_dump=layer_dump, run_official=first, forward=second)
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP", "0")
    exec(compile(ast.Module(body=wrappers, type_ignores=[]), str(path), "exec"), namespace)
    assert namespace["run_official"] is first and namespace["forward"] is second


def test_wide_decode_does_not_capture_either_boundary(monkeypatch, tmp_path):
    import os
    from types import SimpleNamespace
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP", str(tmp_path))
    monkeypatch.delenv("PROBEEP_GRAPH_BACKEND_DECODE", raising=False)
    path = Path(__file__).with_name("sglang_prefill.py")
    install = next(n for n in ast.parse(path.read_text()).body
                   if isinstance(n, ast.FunctionDef) and n.name == "install")
    helper = next(n for n in install.body if isinstance(n, ast.FunctionDef) and n.name == "run_official")
    wrappers = [n for n in install.body if isinstance(n, ast.If)
                and ast.unparse(n.test) == "layer_dump.enabled()"]
    marker, calls = object(), []
    def original(*args):
        calls.append(True)
        return marker
    namespace = dict(os=os, layer_dump=layer_dump, original=original,
        current_batch_placement_execution=lambda: None,
        _normal_graph_capture_active=lambda: False, get_is_extend_in_batch=lambda: False)
    exec(compile(ast.Module(body=[helper, wrappers[0]], type_ignores=[]), str(path), "exec"), namespace)
    namespace["forward"] = namespace["run_official"]
    exec(compile(ast.Module(body=[wrappers[1]], type_ignores=[]), str(path), "exec"), namespace)
    result = namespace["forward"](object(), object(),
        SimpleNamespace(topk_ids=object(), topk_weights=object()))
    assert result is marker and calls == [True]
    assert list(tmp_path.rglob("*.pt")) == []
    assert layer_dump._adapter_entry.get() is None


def test_nonfinite_samples_cannot_look_like_equal_outputs(monkeypatch, tmp_path):
    capture_pair(monkeypatch, tmp_path, "nonfinite")
    result = layer_dump.compare_official_batches(tmp_path, rank=3, layers=(1, 2), left_batch=17, right_batch=18)
    assert result["first_sampled_divergence"] == {"layer": 1, "stage": "input"}
    assert not result["layers"][0]["stages"]["input"]["finite"]
    assert result["layers"][0]["stages"]["input"]["max_abs"] is None




def test_selected_layer_filter_and_boundary_dump(tmp_path, monkeypatch):
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP", str(tmp_path))
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_LAYER", "2")
    assert layer_dump.selected_layer(2) and not layer_dump.selected_layer(1)
    assert layer_dump.dump_boundary(tmp_path, "residency", 3, 1, {"x": torch.ones(1, 2)}) is None
    path = layer_dump.dump_boundary(tmp_path, "residency", 3, 2,
                                    {"x": torch.ones(1, 2), "ids": torch.zeros(1, 2, dtype=torch.int64)},
                                    mode="fp8")
    assert path is not None
    record = torch.load(path, map_location="cpu", weights_only=True)
    assert record["scope"] == "diagnostic_same_input_actual_vs_home_boundary"
    assert record["fields"]["ids"].dtype == torch.int64
