"""Complete logical tensors are distinct from bounded tail-row samples."""

import pytest
import torch

from probeep_runtime import layer_dump


def make_arena(monkeypatch, tmp_path, capacity):
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP", str(tmp_path))
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_MIN_TOKENS", "1")
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_MAX", "4")
    return layer_dump.DeferredOfficialTrace(
        tmp_path,
        layers=(7,),
        hidden_size=3,
        top_k=2,
        dtype=torch.float32,
        device=torch.device("cpu"),
        rank=3,
        tokens_limit=capacity,
        max_batches=2,
        first_batch=17,
        full_rows=True,
    )


def call(arena, rows, batch=17, variant="deepep"):
    source = torch.arange(rows * 3, dtype=torch.float32).reshape(rows, 3)
    ids = torch.arange(rows * 2, dtype=torch.int32).reshape(rows, 2)
    weights = torch.ones((rows, 2)) / 2
    meta = lambda: {"rank": 3, "layer": 7, "batch": batch, "variant": variant, "mode": "CPU_full"}

    def compute():
        return source + 1

    def official():
        return layer_dump.capture_official_call(
            compute,
            source,
            ids,
            weights,
            metadata=meta,
            capture_active=lambda: False,
        )

    value = arena.run(
        lambda: layer_dump.capture_adapter_call(
            official,
            source,
            ids,
            weights,
            metadata=meta,
            capture_active=lambda: False,
        ),
        batch_id=batch,
    )
    arena.drain()
    torch.testing.assert_close(value, source + 1, rtol=0, atol=0)
    return source


@pytest.mark.parametrize("capacity,rows", [(96, 96), (8, 4)])
def test_full_capture_covers_every_active_row_without_changing_output(
    monkeypatch, tmp_path, capacity, rows
):
    arena = make_arena(monkeypatch, tmp_path, capacity)
    pointers = arena.storage_pointers()
    original = call(arena, rows)
    record = layer_dump.load(tmp_path / "official/rank3/deepep_rank3_layer7_batch17.pt")
    assert record["hash_scope"] == "full_logical_tensor"
    assert record["row_start"] == 0 and record["row_end"] == rows
    assert record["tokens_dumped"] == rows
    torch.testing.assert_close(record["adapter_input_values"], original, rtol=0, atol=0)
    torch.testing.assert_close(record["input_values"], original, rtol=0, atol=0)
    torch.testing.assert_close(record["values"], original + 1, rtol=0, atol=0)
    assert arena.storage_pointers() == pointers


def test_full_capture_overflow_is_rejected_not_truncated(monkeypatch, tmp_path):
    arena = make_arena(monkeypatch, tmp_path, 4)
    call(arena, 5)
    assert arena.invalid_frames == 1 and not list(tmp_path.rglob("*.pt"))


def test_reader_rejects_truncated_tensor_labelled_full(monkeypatch, tmp_path):
    arena = make_arena(monkeypatch, tmp_path, 4)
    call(arena, 4)
    call(arena, 4, batch=18, variant="probeep")
    path = tmp_path / "official/rank3/probeep_rank3_layer7_batch18.pt"
    record = layer_dump.load(path)
    for key in layer_dump.DeferredOfficialTrace.fields:
        record[key] = record[key][1:].clone()
    record.update(row_start=1, tokens_dumped=3)
    torch.save(record, path)
    with pytest.raises(ValueError, match="full"):
        layer_dump.compare_official_batches(
            tmp_path,
            rank=3,
            layers=(7,),
            left_batch=17,
            right_batch=18,
            require_adapter_entry=True,
        )
