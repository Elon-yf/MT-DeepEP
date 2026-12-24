"""Host-only control transport must preserve exact data-group membership."""

import pytest

from probeep_runtime import musa_experts


def test_optional_control_group_preserves_original_caller_contract(monkeypatch):
    def forbidden(*args):
        pytest.fail("no control group means no new group lookup")

    monkeypatch.setattr(musa_experts.dist, "get_backend", forbidden)
    assert musa_experts.validate_reuse_metadata_group(object(), None) is None


@pytest.mark.parametrize(
    "backend, control_ranks, valid",
    [
        ("gloo", (0, 1), True),
        ("mccl", (0, 1), False),
        ("gloo", (1, 0), False),
        ("gloo", (0,), False),
        ("gloo", (), False),
    ],
)
def test_control_endpoint_must_be_gloo_with_identical_ordered_membership(
    monkeypatch, backend, control_ranks, valid
):
    data, control = object(), object()
    monkeypatch.setattr(musa_experts.dist, "get_backend", lambda group: backend)
    monkeypatch.setattr(
        musa_experts.dist,
        "get_process_group_ranks",
        lambda group: control_ranks if group is control else (0, 1),
    )
    if valid:
        assert musa_experts.validate_reuse_metadata_group(data, control) is control
    else:
        with pytest.raises(ValueError):
            musa_experts.validate_reuse_metadata_group(data, control)


def test_adapter_uses_ep_cpu_group_not_tp_group(monkeypatch):
    import sys
    import types
    from probeep_runtime import sglang_prefill

    cpu_group = object()
    for name in ("sglang", "sglang.srt", "sglang.srt.distributed"):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    state = types.ModuleType("sglang.srt.distributed.parallel_state")
    state.get_moe_ep_group = lambda: types.SimpleNamespace(cpu_group=cpu_group)
    state.get_tp_group = lambda: pytest.fail("reuse vote must not substitute TP group")
    monkeypatch.setitem(sys.modules, state.__name__, state)
    assert sglang_prefill._ep_cpu_group() is cpu_group
    state.get_moe_ep_group = lambda: types.SimpleNamespace(cpu_group=None)
    with pytest.raises(RuntimeError, match="not initialized"):
        sglang_prefill._ep_cpu_group()


def test_real_two_process_gloo_preserves_production_reuse_decision(tmp_path):
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[1] / "tests/musa_reuse_control_contract.py"
    command = [
        sys.executable,
        str(script),
        "--init-file",
        str(tmp_path / "store"),
        "--output",
        str(tmp_path / "evidence"),
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=60,
        env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    marker = "GLOO_REUSE_CONTROL_CONTRACT_PASS "
    line = next(line for line in result.stdout.splitlines() if line.startswith(marker))
    evidence = json.loads(line[len(marker) :])
    assert evidence["scope"] == "production_forward_control_real_gloo_no_gpu_or_model"
    assert [row["votes"] for row in evidence["results"]] == [[1, 0, 1, 0], [1, 0, 1, 0]]
    for row in evidence["results"]:
        phases = {phase["case"]: phase for phase in row["retirement"]}
        assert phases["both_empty"]["events"] == ["vote"]
        assert phases["released_empty"]["events"] == ["vote"]
        assert phases["peer_only_ipc"]["events"][:3] == ["vote", "sync", "barrier"]
        assert phases["peer_only_ipc"]["retired"] == int(row["rank"] == 1)
        for name in ("peer_cache_only", "peer_graph", "unknown_capabilities"):
            assert phases[name]["events"] == ["vote", "sync", "barrier", "empty"]
