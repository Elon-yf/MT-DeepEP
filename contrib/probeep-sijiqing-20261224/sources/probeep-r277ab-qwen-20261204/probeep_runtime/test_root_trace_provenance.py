"""Saved CPU root metadata prevents cross-DP shape pairing by guesswork."""

import pytest

from probeep_runtime import layer_dump
from probeep_runtime.test_deferred_layer_dump import layer_call, setup_trace


def test_reader_requires_matching_recorded_cpu_root_key(monkeypatch, tmp_path):
    arena = setup_trace(monkeypatch, tmp_path, layers=(7,))
    left_key = (((4,), (4,)), (4, 0), "MAX_LEN", "torch.int64", "torch.int64")
    right_key = (((4,), (4,)), (0, 4), "MAX_LEN", "torch.int64", "torch.int64")
    arena.run(lambda: layer_call(7, 17), batch_id=17, root_shape_key=left_key)
    arena.drain()
    arena.run(lambda: layer_call(7, 18, variant="probeep"), batch_id=18, root_shape_key=right_key)
    arena.drain()
    saved = layer_dump.load(tmp_path / "official/rank3/deepep_rank3_layer7_batch17.pt")
    assert saved["root_shape_key"] == left_key
    with pytest.raises(ValueError, match="provenance"):
        layer_dump.compare_official_batches(
            tmp_path,
            rank=3,
            layers=(7,),
            left_batch=17,
            right_batch=18,
            require_adapter_entry=True,
        )


def test_mutable_cpu_key_is_frozen_before_producer_changes_it(monkeypatch, tmp_path):
    arena = setup_trace(monkeypatch, tmp_path, layers=(7,))
    counts = [4, 0]
    key = [
        [
            [
                4,
            ],
            [
                4,
            ],
        ],
        counts,
        "MAX_LEN",
        "torch.int64",
        "torch.int64",
    ]

    def invoke():
        counts[0] = 999
        return layer_call(7, 17)

    arena.run(invoke, batch_id=17, root_shape_key=key)
    arena.drain()
    saved = layer_dump.load(tmp_path / "official/rank3/deepep_rank3_layer7_batch17.pt")
    assert saved["root_shape_key"] == (
        ((4,), (4,)),
        (4, 0),
        "MAX_LEN",
        "torch.int64",
        "torch.int64",
    )


def test_non_cpu_metadata_rejects_capture_not_original_result(monkeypatch, tmp_path):
    import torch

    arena = setup_trace(monkeypatch, tmp_path, layers=(7,))
    marker = object()
    calls = []
    result = arena.run(
        lambda: calls.append(1) or marker,
        batch_id=17,
        root_shape_key={"not_cpu_structure": torch.ones(2)},
    )
    assert result is marker and calls == [1]
    assert arena.accepted_frames == 0 and arena.skipped_frames == 1
    assert not list(tmp_path.rglob("*.pt"))


def test_status_json_failure_preserves_original_producer_error(monkeypatch, tmp_path):
    import json

    arena = setup_trace(monkeypatch, tmp_path, layers=(7,))
    error = RuntimeError("original producer")

    def fail_json(*args, **kwargs):
        raise TypeError("status cannot serialize")

    def fail_producer():
        raise error

    monkeypatch.setattr(json, "dumps", fail_json)
    with pytest.raises(RuntimeError) as caught:
        arena.run(fail_producer, batch_id=17)
    assert caught.value is error and arena.status_error == "TypeError"
