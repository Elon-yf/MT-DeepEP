"""CPU mocks for opt-in executor capture; no SGLang or device initialization."""
from collections import namedtuple
import sys
from types import ModuleType

import pytest
import torch

from probeep_runtime import layer_dump


@pytest.fixture
def capture_env(tmp_path, monkeypatch):
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP", str(tmp_path))
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_LAYER", "2")
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_MAX", "8")
    monkeypatch.setenv("PROBEEP_NORMAL_DISPATCH_DUMP_BYTES", str(1 << 20))
    gemm_module = ModuleType("sglang.srt.layers.deep_gemm_wrapper")
    gather_module = ModuleType("sglang.kernels.ops.moe.ep_moe_kernels")

    def original_gemm(a, b, output, m_indices, **kwargs):
        output.fill_(float(a[0].float().sum()))
        return "gemm-result"

    def original_gather(hidden_states, topk_ids, topk_weights, output_index, gather_out):
        gather_out.copy_(hidden_states)
        return "gather-result"

    gemm_module.grouped_gemm_nt_f8f8bf16_contig = original_gemm
    gather_module.ep_gather = original_gather
    monkeypatch.setitem(sys.modules, gemm_module.__name__, gemm_module)
    monkeypatch.setitem(sys.modules, gather_module.__name__, gather_module)
    return tmp_path, gemm_module, gather_module, original_gemm, original_gather


def metadata(role="actual", call=1):
    return dict(rank=3, layer=2, call=call, role=role, root_generation=17)


def inputs():
    return (torch.arange(256, dtype=torch.float32).reshape(2, 128),
            torch.zeros((2, 1), dtype=torch.int64),
            torch.ones((2, 1), dtype=torch.float32))


def exercise_pipeline(source, ids, gates, gemm_module, gather_module):
    packed = source.to(torch.float16)
    scale = torch.ones((2, 1), dtype=torch.float32)
    indices = torch.zeros(2, dtype=torch.int32)
    weights = torch.ones((1, 256, 128), dtype=torch.float16)
    weight_scale = torch.ones((1, 2, 1), dtype=torch.float32)
    gateup = torch.empty((2, 256), dtype=torch.float16)
    assert gemm_module.grouped_gemm_nt_f8f8bf16_contig(
        (packed, scale), (weights, weight_scale), gateup, indices,
        alignment_m=256) == "gemm-result"
    down_input = gateup[:, :128].contiguous()
    down = torch.empty_like(source)
    assert gemm_module.grouped_gemm_nt_f8f8bf16_contig(
        (down_input, scale), (weights[:, :128], weight_scale), down, indices,
        alignment_m=256) == "gemm-result"
    output = torch.empty_like(down)
    output_index = torch.arange(2, dtype=torch.int32).reshape(2, 1)
    assert gather_module.ep_gather(down, ids, gates, output_index, output) == "gather-result"
    return output


def test_actual_home_and_call_identity_capture_full_stages_and_restore(capture_env):
    root, gemm_module, gather_module, original_gemm, original_gather = capture_env
    source, ids, gates = inputs()
    Handle = namedtuple("Handle", "recv_src_meta heads")
    handle = Handle(torch.tensor([[11, 12]], dtype=torch.int32), [torch.tensor([13]), 14])

    def invoke():
        assert layer_dump.executor_capture_active()
        layer_dump.observe_executor_boundary("dispatch_received", {"handle": handle})
        output = exercise_pipeline(source, ids, gates, gemm_module, gather_module)
        layer_dump.observe_executor_boundary("before_native_combine", output)
        layer_dump.observe_executor_boundary("after_native_combine", output)
        return output

    for role, call in (("actual", 1), ("home", 1), ("actual", 2)):
        result = layer_dump.capture_executor_call(invoke, source, ids, gates,
                                                  metadata=metadata(role, call))
        assert result.shape == source.shape
        assert gemm_module.grouped_gemm_nt_f8f8bf16_contig is original_gemm
        assert gather_module.ep_gather is original_gather
        assert not layer_dump.executor_capture_active()
    paths = sorted(root.glob("executor_*.pt"))
    assert len(paths) == 3
    record = torch.load(paths[0], weights_only=True)
    assert record["complete"] and record["coverage"] == {
        "gemms": 2, "ep_gather": 1, "expected_contiguous_stages_observed": True}
    names = [row["name"] for row in record["boundaries"]]
    assert names == ["dispatch_received", "gemm1_input", "gemm1_output", "gemm2_input",
                     "gemm2_output", "ep_gather_input", "ep_gather_output_pre_native_combine",
                     "before_native_combine", "after_native_combine"]
    saved_handle = record["boundaries"][0]["payload"]["handle"]["fields"]
    assert torch.equal(saved_handle["recv_src_meta"], handle.recv_src_meta)
    assert torch.equal(saved_handle["heads"][0], handle.heads[0])
    assert saved_handle["heads"][1] == 14
    torch.testing.assert_close(record["inputs"]["source"], source)
    torch.testing.assert_close(record["combined_output"], result)
    assert record["weight_banks"][0]["parts"][0]["shape"] == [1, 256, 128]
    assert set(record["weight_banks"][0]["parts"][0]) == {
        "shape", "stride", "dtype", "device", "data_ptr", "storage_offset"}
    assert "values" not in record["weight_banks"][0]["parts"][0]
    source.zero_()
    assert record["inputs"]["source"].count_nonzero() > 0


def test_executor_exception_is_preserved_and_originals_restored(capture_env):
    root, gemm_module, gather_module, original_gemm, original_gather = capture_env
    source, ids, gates = inputs()
    failure = ValueError("actual executor failed")

    def invoke():
        exercise_pipeline(source, ids, gates, gemm_module, gather_module)
        raise failure

    with pytest.raises(ValueError, match="actual executor failed") as error:
        layer_dump.capture_executor_call(invoke, source, ids, gates, metadata=metadata())
    assert error.value is failure
    assert gemm_module.grouped_gemm_nt_f8f8bf16_contig is original_gemm
    assert gather_module.ep_gather is original_gather
    assert not layer_dump.executor_capture_active()
    record = torch.load(next(root.glob("*.pt")), weights_only=True)
    assert record["complete"] is False and record["error"]["type"] == "ValueError"


@pytest.mark.parametrize("enabled,layer", [(False, 2), (True, 1)])
def test_disabled_or_nonselected_never_accesses_tensors_or_imports(monkeypatch, tmp_path, enabled, layer):
    import importlib

    class Poison:
        def __getattribute__(self, name):
            pytest.fail("skipped capture touched tensor: " + name)

    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP", str(tmp_path) if enabled else "0")
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_LAYER", "2")
    monkeypatch.setattr(importlib, "import_module", lambda *args: pytest.fail("skipped capture imported SGLang"))
    monkeypatch.setattr(layer_dump, "_config", lambda: pytest.fail("skipped capture read quota"))
    marker = object()
    result = layer_dump.capture_executor_call(lambda: marker, Poison(), Poison(), Poison(),
                                              metadata=dict(metadata(), layer=layer))
    assert result is marker and not list(tmp_path.iterdir())
    layer_dump.observe_executor_boundary("unused", Poison())


def test_nested_capture_is_refused_and_outer_patch_owner_restores(capture_env):
    _, gemm_module, gather_module, original_gemm, original_gather = capture_env
    source, ids, gates = inputs()

    def nested():
        return layer_dump.capture_executor_call(lambda: source, source, ids, gates,
                                                 metadata=metadata("home"))

    with pytest.raises(RuntimeError, match="nested executor"):
        layer_dump.capture_executor_call(nested, source, ids, gates, metadata=metadata())
    assert gemm_module.grouped_gemm_nt_f8f8bf16_contig is original_gemm
    assert gather_module.ep_gather is original_gather


def test_tensor_budget_checks_before_copy_and_restores_patches(capture_env, monkeypatch):
    root, gemm_module, gather_module, original_gemm, original_gather = capture_env
    monkeypatch.setenv("PROBEEP_NORMAL_DISPATCH_DUMP_BYTES", "65536")
    source, ids, gates = inputs()
    output = torch.empty((2, 16384), dtype=torch.float32)
    original_layout = layer_dump._tensor_layout

    def metadata_without_oversized_copy(value):
        assert value is not output, "oversized output was accessed after budget refusal"
        return original_layout(value)

    monkeypatch.setattr(layer_dump, "_tensor_layout", metadata_without_oversized_copy)

    def invoke():
        return gemm_module.grouped_gemm_nt_f8f8bf16_contig(
            (source, torch.ones(2, 1)), (torch.ones(1, 1, 128), torch.ones(1)),
            output, torch.zeros(2, dtype=torch.int32))

    with pytest.raises(layer_dump.BoundaryCaptureBudgetError, match="coverage incomplete"):
        layer_dump.capture_executor_call(invoke, source, ids, gates, metadata=metadata())
    assert gemm_module.grouped_gemm_nt_f8f8bf16_contig is original_gemm
    assert gather_module.ep_gather is original_gather
    record = torch.load(next(root.glob("*.pt")), weights_only=True)
    assert not record["complete"]
    assert record["coverage"]["gemms"] == 0


def test_boundary_file_count_cap_and_per_file_bytes(capture_env, monkeypatch):
    root, *_ = capture_env
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_MAX", "1")
    layer_dump.dump_boundary(root, "first", 0, 2, {"x": torch.ones(2)})
    with pytest.raises(layer_dump.BoundaryCaptureBudgetError, match="max files"):
        layer_dump.dump_boundary(root, "second", 0, 2, {"x": torch.ones(2)})
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_MAX", "1024")
    monkeypatch.setenv("PROBEEP_NORMAL_DISPATCH_DUMP_BYTES", "8")
    with pytest.raises(layer_dump.BoundaryCaptureBudgetError, match="tensor bytes"):
        layer_dump.dump_boundary(root, "too_large", 0, 2, {"x": torch.ones(3)})
    assert len(list(root.glob("*.pt"))) == 1


def test_total_quota_refuses_existing_oversized_artifact(capture_env, monkeypatch):
    root, *_ = capture_env
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_MAX", "2")
    monkeypatch.setenv("PROBEEP_NORMAL_DISPATCH_DUMP_BYTES", "1024")
    (root / "legacy.pt").write_bytes(b"x" * 2048)
    with pytest.raises(layer_dump.BoundaryCaptureBudgetError, match="total bytes"):
        layer_dump.dump_boundary(root, "no_room", 0, 2, {"x": torch.ones(1)})


def test_serialization_overhead_is_part_of_per_file_quota(capture_env, monkeypatch):
    root, *_ = capture_env
    monkeypatch.setenv("PROBEEP_NORMAL_DISPATCH_DUMP_BYTES", "1024")
    with pytest.raises(layer_dump.BoundaryCaptureBudgetError, match="serialized file bytes"):
        layer_dump.dump_boundary(root, "overhead", 0, 2, {"x": torch.ones(1)})
    assert not list(root.glob("*.pt"))


def test_projected_hot_rank_exceeds_existing_64_mib_without_allocating_tensors():
    estimate = layer_dump.executor_capture_size_estimate(
        source_rows=2048, recv_rows=131072, compact_rows=131072,
        hidden=4096, intermediate=2048, topk=8)
    assert estimate["raw_tensor_bytes_lower_bound"] == sum(estimate["parts"].values())
    assert estimate["parts"]["gemm1"] > 1 << 30
    assert estimate["raw_tensor_bytes_lower_bound"] > 64 << 20


def test_successful_fused_bypass_is_not_complete_capture(capture_env):
    root, *_ = capture_env
    source, ids, gates = inputs()
    result = layer_dump.capture_executor_call(lambda: source, source, ids, gates,
                                              metadata=metadata())
    assert result is source
    record = torch.load(next(root.glob("*.pt")), weights_only=True)
    assert record["invocation_completed"] and not record["complete"]
    assert not record["coverage"]["expected_contiguous_stages_observed"]
    assert "exactly_two_contiguous_fp8_gemms" in record["missing_coverage"]
    assert "dispatch_received.handle" in record["missing_coverage"]
