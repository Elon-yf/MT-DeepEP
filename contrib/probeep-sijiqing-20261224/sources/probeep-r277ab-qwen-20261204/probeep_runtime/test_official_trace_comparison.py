"""Compare same-arm successful and failed captures without retagging evidence."""

import pytest

from probeep_runtime import layer_dump
from probeep_runtime.test_deferred_layer_dump import layer_call, setup_trace


def test_same_arm_comparison_preserves_original_variant_and_batch(monkeypatch, tmp_path):
    arena = setup_trace(monkeypatch, tmp_path, layers=(7,))
    arena.run(lambda: layer_call(7, 17, variant="probeep"), batch_id=17)
    arena.drain()
    arena.run(lambda: layer_call(7, 18, variant="probeep", gate_change=True), batch_id=18)
    arena.drain()
    result = layer_dump.compare_official_batches(
        tmp_path,
        rank=3,
        layers=(7,),
        left_batch=17,
        right_batch=18,
        left_variant="probeep",
        right_variant="probeep",
        require_adapter_entry=True,
    )
    assert result["left_variant"] == result["right_variant"] == "probeep"
    assert result["left_batch"] == 17 and result["right_batch"] == 18
    assert result["first_sampled_divergence"] == {"layer": 7, "stage": "input"}
    changes = result["layers"][0]["sampled_gate_boundary_changes"]
    assert not any(changes["left"].values()) and any(changes["right"].values())


def test_comparison_rejects_unsupported_variant_before_loading(tmp_path):
    with pytest.raises(ValueError):
        layer_dump.compare_official_batches(
            tmp_path,
            rank=3,
            layers=(7,),
            left_batch=17,
            right_batch=18,
            left_variant="fabricated",
            right_variant="probeep",
        )
