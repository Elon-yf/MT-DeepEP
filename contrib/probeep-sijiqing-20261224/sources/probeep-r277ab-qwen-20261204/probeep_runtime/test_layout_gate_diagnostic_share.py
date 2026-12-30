"""Resolve diagnostic shares from the same host scalars on every backend."""

from types import SimpleNamespace

import pytest
import torch

from probeep_runtime import sglang_prefill as gate


@pytest.mark.parametrize("biased_div", [False, True], ids=["cpu", "biased_backend"])
@pytest.mark.parametrize("maximum,mean", [(1024.0, 32.0), (7.0, 2.0), (1.0, 0.0)])
def test_resolver_canonical_share_has_one_bulk_read_and_no_device_division(
    monkeypatch, biased_div, maximum, mean
):
    monkeypatch.setattr(gate.hot_gate_ema, "enabled", lambda: False)
    monkeypatch.delenv("PROBEEP_NORMAL_GATE_EVIDENCE", raising=False)
    maximum_tensor, mean_tensor = torch.tensor(maximum), torch.tensor(mean)
    divisions, reads, waits = [], [], []
    original_div, original_cpu = torch.Tensor.__truediv__, torch.Tensor.cpu

    def backend_div(left, right):
        result = original_div(left, right)
        if left.data_ptr() == maximum_tensor.data_ptr():
            divisions.append((left, right))
            if biased_div:
                # The device implementation's reciprocal rounding can differ
                # even when its input statistics exactly match the CPU mirror.
                return result + torch.tensor(0.000003814697265625)
        return result

    def copy_to_cpu(tensor, *args, **kwargs):
        reads.append((tuple(tensor.shape), tensor.numel() * tensor.element_size()))
        return original_cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "__truediv__", backend_div)
    monkeypatch.setattr(torch.Tensor, "cpu", copy_to_cpu)
    payload = torch.tensor([0, 227, -227, 17, -17, 2], dtype=torch.int64)
    before = payload.clone()
    decision = gate._NormalLayoutGateDecision(
        work=SimpleNamespace(wait=lambda: waits.append("wait")),
        values=payload,
        world=16,
        batch_value=17,
        histogram=torch.tensor([1], dtype=torch.int32),
        stats=(torch.tensor(0.0), torch.tensor(0.0), maximum_tensor, mean_tensor),
        diagnostics={"tokens_per_rank_local": 227},
    )
    result = decision.resolve()
    assert decision.diagnostics["hot_share"] == maximum / max(1.0, mean)
    assert divisions == []
    assert reads == [((2,), 8)]
    assert waits == ["wait"]
    torch.testing.assert_close(payload, before, rtol=0, atol=0)
    assert decision.resolve() is result
    assert waits == ["wait"] and reads == [((2,), 8)]
