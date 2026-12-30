"""Bounded device-snapshot lifecycle; CPU checks do not prove device semantics."""

import pytest
import torch

from probeep_runtime import layer_dump


def setup_trace(
    monkeypatch, tmp_path, *, module=None, layers=(7, 2), max_batches=3, first_batch=17
):
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP", str(tmp_path))
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_MIN_TOKENS", "1")
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_TOKENS", "2")
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_TAIL", "1")
    arena = layer_dump.DeferredOfficialTrace(
        tmp_path,
        layers=layers,
        hidden_size=3,
        top_k=2,
        dtype=torch.float32,
        device=torch.device("cpu"),
        rank=3,
        tokens_limit=2,
        max_batches=max_batches,
        first_batch=first_batch,
        device_module=module,
    )
    return arena


def layer_call(
    layer, batch, *, variant="deepep", gate_change=False, invoke=None, ids_dtype=torch.int64
):
    source = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    ids = torch.arange(8, dtype=ids_dtype).reshape(4, 2)
    weights = torch.arange(8, dtype=torch.float32).reshape(4, 2) / 8
    metadata = lambda: {
        "variant": variant,
        "rank": 3,
        "layer": layer,
        "batch": batch,
        "mode": "fp8",
    }
    result = source + 10

    def compute():
        if invoke is not None:
            invoke()
        source.fill_(-9)
        return result

    def gate():
        if gate_change:
            source.add_(2)
            ids.add_(1)
            weights.add_(0.25)
        return layer_dump.capture_official_call(
            compute,
            source,
            ids,
            weights,
            metadata=metadata,
            capture_active=lambda: False,
        )

    returned = layer_dump.capture_adapter_call(
        gate,
        source,
        ids,
        weights,
        metadata=metadata,
        capture_active=lambda: False,
    )
    assert returned is result
    return returned


def test_no_layer_cpu_copy_or_storage_allocation_then_exact_three_boundaries(monkeypatch, tmp_path):
    arena = setup_trace(monkeypatch, tmp_path)
    original_to = torch.Tensor.to
    pointers = arena.storage_pointers()

    def guarded_to(tensor, *args, **kwargs):
        assert arena.state != "CAPTURING", "layer performed a host/device conversion"
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", guarded_to)
    result = object()

    def forward():
        layer_call(7, 17, gate_change=True)
        layer_call(2, 17)
        assert not list(tmp_path.rglob("*.pt"))
        return result

    assert arena.run(forward, batch_id=17) is result
    assert arena.state == "SEALED"
    assert not list(tmp_path.rglob("*.pt"))
    assert arena.reap_ready() is True
    record = layer_dump.load(tmp_path / "official/rank3/deepep_rank3_layer7_batch17.pt")
    expected = torch.arange(12, dtype=torch.float32).reshape(4, 3)[-2:]
    torch.testing.assert_close(record["adapter_input_values"], expected, rtol=0, atol=0)
    torch.testing.assert_close(record["input_values"], expected + 2, rtol=0, atol=0)
    torch.testing.assert_close(record["values"], expected + 10, rtol=0, atol=0)
    assert "deferred" in record["timing_scope"]
    assert arena.storage_pointers() == pointers
    assert arena.state == "FREE"
    assert arena.reap_ready() is False


class FakeDevice:
    def __init__(self):
        self.stream = object()
        self.ready = True
        self.actions = []
        self.event = self
        self.records = 0

    def is_current_stream_capturing(self):
        return False

    def current_stream(self):
        return self.stream

    def Event(self, **kwargs):
        return self

    def record(self, stream):
        self.last_recorded_stream = stream
        self.records += 1
        self.ready = False

    def query(self):
        return self.ready

    def synchronize(self):
        self.complete()

    def complete(self):
        for action in self.actions:
            action()
        self.actions.clear()
        self.ready = True


def test_pending_frame_never_reused_and_original_exception_preserved(monkeypatch, tmp_path):
    device = FakeDevice()
    arena = setup_trace(monkeypatch, tmp_path, module=device, layers=(7,))
    error = RuntimeError("producer failed")

    def fail():
        raise error

    def forward():
        return layer_call(7, 17, invoke=fail)

    with pytest.raises(RuntimeError) as caught:
        arena.run(forward, batch_id=17)
    assert caught.value is error
    assert layer_dump._deferred_frame.get() is None
    assert layer_dump._adapter_entry.get() is None
    assert arena.state == "SEALED"
    assert arena.reap_ready() is False
    marker = object()
    calls = []
    assert arena.run(lambda: calls.append(1) or marker, batch_id=18) is marker
    assert calls == [1] and arena.state == "SEALED"
    device.complete()
    assert arena.reap_ready() is True
    assert arena.state == "FREE"
    assert not list(tmp_path.rglob("*.pt"))


@pytest.mark.parametrize("layers", [(2, 7), (7, 7), (7,), (7, 9)])
def test_incomplete_duplicate_or_wrong_order_is_not_published(monkeypatch, tmp_path, layers):
    arena = setup_trace(monkeypatch, tmp_path)
    marker = object()

    def forward():
        for layer in layers:
            layer_call(layer, 17)
        return marker

    assert arena.run(forward, batch_id=17) is marker
    arena.drain()
    assert arena.invalid_frames == 1
    assert not list(tmp_path.rglob("*.pt"))


def test_quota_does_not_fall_back_to_synchronous_capture(monkeypatch, tmp_path):
    arena = setup_trace(monkeypatch, tmp_path, layers=(7,), max_batches=1)
    arena.run(lambda: layer_call(7, 17), batch_id=17)
    arena.drain()
    arena.run(lambda: layer_call(7, 18), batch_id=18)
    assert len(list(tmp_path.rglob("*.pt"))) == 1
    assert arena.skipped_frames == 1


def test_delayed_copy_queue_preserves_enqueue_boundaries(monkeypatch, tmp_path):
    device = FakeDevice()
    arena = setup_trace(monkeypatch, tmp_path, module=device, layers=(7,))
    source = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    ids = torch.arange(8, dtype=torch.int64).reshape(4, 2)
    weights = torch.arange(8, dtype=torch.float32).reshape(4, 2) / 8
    expected = source.clone()[-2:]
    original_copy = torch.Tensor.copy_

    def enqueue_copy(destination, value, *args, **kwargs):
        device.actions.append(lambda: original_copy(destination, value))
        return destination

    monkeypatch.setattr(torch.Tensor, "copy_", enqueue_copy)
    info = lambda: {"variant": "deepep", "rank": 3, "layer": 7, "batch": 17, "mode": "fp8"}
    calls = []

    def compute():
        calls.append(1)
        device.actions.append(lambda: source.mul_(3))
        return source

    def gate():
        device.actions.extend(
            (lambda: source.add_(2), lambda: ids.add_(1), lambda: weights.add_(0.25))
        )
        return layer_dump.capture_official_call(
            compute,
            source,
            ids,
            weights,
            metadata=info,
            capture_active=lambda: False,
        )

    def forward():
        result = layer_dump.capture_adapter_call(
            gate,
            source,
            ids,
            weights,
            metadata=info,
            capture_active=lambda: False,
        )
        device.actions.append(lambda: source.fill_(-9))
        return result

    assert arena.run(forward, batch_id=17) is source
    assert calls == [1]
    assert arena.reap_ready() is False
    assert not list(tmp_path.rglob("*.pt"))
    device.complete()
    assert arena.reap_ready() is True
    record = layer_dump.load(tmp_path / "official/rank3/deepep_rank3_layer7_batch17.pt")
    torch.testing.assert_close(record["adapter_input_values"], expected, rtol=0, atol=0)
    torch.testing.assert_close(record["input_values"], expected + 2, rtol=0, atol=0)
    torch.testing.assert_close(record["values"], (expected + 2) * 3, rtol=0, atol=0)
    assert bool((source == -9).all())


def test_capture_mode_cannot_query_or_record_events(monkeypatch, tmp_path):
    device = FakeDevice()
    arena = setup_trace(monkeypatch, tmp_path, module=device, layers=(7,))
    monkeypatch.setattr(device, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(device, "query", lambda: pytest.fail("queried during graph capture"))
    monkeypatch.setattr(
        device, "record", lambda *args: pytest.fail("recorded during graph capture")
    )
    arena.run(lambda: layer_call(7, 17), batch_id=17)
    assert arena.state == "FREE" and arena.skipped_frames == 1
    assert not list(tmp_path.rglob("*.pt"))


def test_changed_caller_stream_invalidates_frame_without_changing_result(monkeypatch, tmp_path):
    device = FakeDevice()
    arena = setup_trace(monkeypatch, tmp_path, module=device, layers=(7,))
    caller = device.stream
    result = arena.run(
        lambda: layer_call(7, 17, invoke=lambda: setattr(device, "stream", object())),
        batch_id=17,
    )
    assert result.shape == (4, 3)
    assert device.last_recorded_stream is caller
    arena.drain()
    assert arena.invalid_frames == 1
    assert not list(tmp_path.rglob("*.pt"))


def test_query_failure_quarantines_storage_and_does_not_reuse_it(monkeypatch, tmp_path):
    device = FakeDevice()
    arena = setup_trace(monkeypatch, tmp_path, module=device, layers=(7,))
    arena.run(lambda: layer_call(7, 17), batch_id=17)
    pointers = arena.storage_pointers()
    references = tuple(arena.references)

    def fail_query():
        raise RuntimeError("completion unknown")

    monkeypatch.setattr(device, "query", fail_query)
    with pytest.raises(RuntimeError, match="completion unknown"):
        arena.reap_ready()
    assert arena.state == "QUARANTINED" and arena.poisoned
    assert len(arena.references) == len(references) == 7
    assert arena.storage_pointers() == pointers
    marker = object()
    assert arena.run(lambda: marker, batch_id=18) is marker
    assert arena.storage_pointers() == pointers
    assert not list(tmp_path.rglob("*.pt"))


def test_missing_frame_commit_rejects_complete_file_prefix(monkeypatch, tmp_path):
    from pathlib import Path

    arena = setup_trace(monkeypatch, tmp_path, layers=(7,))
    arena.run(lambda: layer_call(7, 17), batch_id=17)
    arena.drain()
    original_open = Path.open

    def fail_commit(path, *args, **kwargs):
        if path.name == "probeep_rank3_batch18.json":
            raise OSError("metadata write failed")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_commit)
    arena.run(lambda: layer_call(7, 18, variant="probeep"), batch_id=18)
    arena.drain()
    assert arena.invalid_frames == 1 and arena.written_frames == 1
    assert len(list(tmp_path.rglob("*.pt"))) == 2
    with pytest.raises(ValueError, match="missing frame commit"):
        layer_dump.compare_official_batches(
            tmp_path,
            rank=3,
            layers=(7,),
            left_batch=17,
            right_batch=18,
            require_adapter_entry=True,
        )


def test_serialization_runtime_error_does_not_block_next_producer(monkeypatch, tmp_path):
    arena = setup_trace(monkeypatch, tmp_path, layers=(7,))
    arena.run(lambda: layer_call(7, 17), batch_id=17)

    def fail_save(*args, **kwargs):
        raise RuntimeError("PyTorchStreamWriter failed writing file")

    monkeypatch.setattr(torch, "save", fail_save)
    marker = object()
    calls = []
    assert arena.run(lambda: calls.append(1) or marker, batch_id=18) is marker
    assert calls == [1] and not arena.poisoned
    assert arena.invalid_frames == 1


def test_retire_failure_preserves_producer_exception_and_references(monkeypatch, tmp_path):
    device = FakeDevice()
    arena = setup_trace(monkeypatch, tmp_path, module=device, layers=(7,))
    producer = RuntimeError("producer error")
    retirement = RuntimeError("retirement error")

    def fail_producer():
        raise producer

    def fail_retire(*args):
        raise retirement

    monkeypatch.setattr(device, "record", fail_retire)
    with pytest.raises(RuntimeError) as caught:
        arena.run(lambda: layer_call(7, 17, invoke=fail_producer), batch_id=17)
    assert caught.value is producer
    assert arena.retirement_error is retirement
    assert arena.state == "QUARANTINED" and arena.poisoned
    assert len(arena.references) == 6
    assert layer_dump._deferred_frame.get() is None
    assert layer_dump._adapter_entry.get() is None


@pytest.mark.parametrize("operation", ["reap_ready", "drain"])
def test_other_thread_cannot_reap_or_drain_before_query(monkeypatch, tmp_path, operation):
    import threading

    device = FakeDevice()
    arena = setup_trace(monkeypatch, tmp_path, module=device, layers=(7,))
    arena.run(lambda: layer_call(7, 17), batch_id=17)
    references = tuple(id(value) for value in arena.references)
    queries = []
    monkeypatch.setattr(device, "query", lambda: queries.append(1) or False)
    monkeypatch.setattr(device, "synchronize", lambda: pytest.fail("foreign thread waited"))
    errors = []

    def foreign():
        try:
            getattr(arena, operation)()
        except RuntimeError as error:
            errors.append(error)

    thread = threading.Thread(target=foreign)
    thread.start()
    thread.join(2)
    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
    assert not queries and arena.state == "SEALED"
    assert tuple(id(value) for value in arena.references) == references


def test_same_thread_nested_reaping_is_rejected_before_second_query(monkeypatch, tmp_path):
    device = FakeDevice()
    arena = setup_trace(monkeypatch, tmp_path, module=device, layers=(7,))
    arena.run(lambda: layer_call(7, 17), batch_id=17)
    entered = []

    def query():
        if not entered:
            entered.append(1)
            with pytest.raises(RuntimeError, match="nested"):
                arena.reap_ready()
        return False

    monkeypatch.setattr(device, "query", query)
    assert arena.reap_ready() is False
    assert entered == [1] and arena.state == "SEALED" and not arena.poisoned


@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_native_router_index_dtype_is_preserved_without_reallocation(
    monkeypatch, tmp_path, ids_dtype
):
    arena = setup_trace(monkeypatch, tmp_path, layers=(7,))
    pointers = arena.storage_pointers()
    arena.run(lambda: layer_call(7, 17, ids_dtype=ids_dtype), batch_id=17)
    arena.drain()
    assert arena.written_frames == 1 and arena.invalid_frames == 0
    record = layer_dump.load(tmp_path / "official/rank3/deepep_rank3_layer7_batch17.pt")
    assert record["adapter_topk_ids"].dtype == record["topk_ids"].dtype == ids_dtype
    torch.testing.assert_close(
        record["topk_ids"], torch.arange(8, dtype=ids_dtype).reshape(4, 2)[-2:], rtol=0, atol=0
    )
    assert arena.storage_pointers() == pointers


def test_floating_router_ids_are_not_silently_converted(monkeypatch, tmp_path):
    arena = setup_trace(monkeypatch, tmp_path, layers=(7,))
    arena.run(lambda: layer_call(7, 17, ids_dtype=torch.float32), batch_id=17)
    arena.drain()
    assert arena.invalid_frames == 1 and not list(tmp_path.rglob("*.pt"))


def test_late_window_and_status_do_not_spend_quota_on_earlier_roots(monkeypatch, tmp_path):
    import json

    arena = setup_trace(monkeypatch, tmp_path, layers=(7,), max_batches=3, first_batch=20)
    arena.run(lambda: layer_call(7, 17), batch_id=17)
    assert arena.accepted_frames == 0 and arena.skipped_frames == 1
    arena.run(lambda: layer_call(7, 20), batch_id=20)
    arena.drain()
    arena.run(lambda: layer_call(7, 23), batch_id=23)
    assert arena.accepted_frames == arena.written_frames == 1
    status = json.loads((tmp_path / "official/rank3/status.json").read_text())
    assert status["window_start"] == 20 and status["window_stop_exclusive"] == 23
    assert status["last_root"] == 23 and status["last_captured_batch"] == 20
    assert status["accepted"] == status["written"] == 1 and status["skipped"] == 2


def test_ineligible_root_cannot_consume_frame_or_fall_back_to_cpu(monkeypatch, tmp_path):
    arena = setup_trace(monkeypatch, tmp_path, layers=(7,))
    arena.run(lambda: layer_call(7, 17), batch_id=17, capture_eligible=False)
    assert arena.accepted_frames == 0 and arena.skipped_frames == 1
    assert not list(tmp_path.rglob("*.pt"))
    arena.run(lambda: layer_call(7, 18), batch_id=18)
    arena.drain()
    assert arena.written_frames == 1
