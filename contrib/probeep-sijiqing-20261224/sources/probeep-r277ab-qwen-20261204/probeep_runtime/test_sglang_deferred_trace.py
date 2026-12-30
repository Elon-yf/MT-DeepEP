"""Metadata-only preparation and actual root/completion integration contracts."""

from types import SimpleNamespace

import pytest
import torch

from probeep_runtime import sglang_deferred_trace as owner


def classes(events):
    marker = object()

    class Scheduler:
        def process_batch_result(self, batch, result):
            events.append("result")
            return marker

    class Receiver:
        def recv_requests(self):
            events.append("recv")
            return []

    return Scheduler, Receiver, marker


def test_completion_and_idle_tick_share_nonblocking_reaper():
    events = []
    scheduler_type, receiver_type, marker = classes(events)

    class Arena:
        state = "SEALED"

        def reap_ready(self):
            events.append("reap")
            self.state = "FREE"
            return True

    arena = Arena()
    owner.install_scheduler_completion_hooks(arena, scheduler_type, receiver_type)
    owner.install_scheduler_completion_hooks(arena, scheduler_type, receiver_type)
    assert scheduler_type().process_batch_result(None, None) is marker
    assert events == ["result", "reap"]
    arena.state = "SEALED"
    assert receiver_type().recv_requests() == []
    assert events[-2:] == ["reap", "recv"]
    assert receiver_type().recv_requests() == []
    assert events[-1] == "recv"


def test_pending_tick_does_not_wait_or_replace_requests():
    events = []
    scheduler_type, receiver_type, _ = classes(events)
    arena = SimpleNamespace(state="SEALED", reap_ready=lambda: events.append("pending") or False)
    owner.install_scheduler_completion_hooks(arena, scheduler_type, receiver_type)
    receiver = receiver_type()
    assert receiver.recv_requests() == receiver.recv_requests() == []
    assert events == ["pending", "recv", "pending", "recv"]


def test_original_processing_exception_is_not_replaced():
    events = []
    scheduler_type, receiver_type, _ = classes(events)
    original = RuntimeError("original processing")

    def fail(self, batch, result):
        raise original

    scheduler_type.process_batch_result = fail
    arena = SimpleNamespace(
        state="SEALED", reap_ready=lambda: pytest.fail("reaped after original failure")
    )
    owner.install_scheduler_completion_hooks(arena, scheduler_type, receiver_type)
    with pytest.raises(RuntimeError) as caught:
        scheduler_type().process_batch_result(None, None)
    assert caught.value is original


def test_second_owner_is_rejected_without_partial_install():
    events = []
    scheduler_type, receiver_type, _ = classes(events)
    first = SimpleNamespace(state="FREE")
    owner.install_scheduler_completion_hooks(first, scheduler_type, receiver_type)
    method = scheduler_type.process_batch_result
    with pytest.raises(RuntimeError, match="owner"):
        owner.install_scheduler_completion_hooks(
            SimpleNamespace(state="FREE"), scheduler_type, receiver_type
        )
    assert scheduler_type.process_batch_result is method


def test_off_requires_no_model_or_device_access(monkeypatch):
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_DEFERRED", "0")
    assert owner.prepare_model_trace(object(), ()) is None


@pytest.mark.parametrize("full_rows", [False, True])
def test_prepare_derives_order_dtype_device_and_budget(monkeypatch, tmp_path, full_rows):
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_FULL_ROWS", "1" if full_rows else "0")
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_FIRST_BATCH", "1")
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_DEFERRED", "1")
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP", str(tmp_path))
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_TOKENS", "96" if full_rows else "2")
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_MAX", "8")
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 3)
    attached = []
    monkeypatch.setattr(
        owner, "install_scheduler_completion_hooks", lambda arena: attached.append(arena)
    )
    modules = tuple(
        SimpleNamespace(layer_id=layer, hidden_size=3, top_k=2, w13_weight=torch.zeros(1))
        for layer in (7, 2)
    )
    arena = owner.prepare_model_trace(SimpleNamespace(dtype=torch.float32), modules)
    assert arena.layers == (7, 2) and arena.rank == 3
    assert arena.hidden_size == 3 and arena.top_k == 2
    assert arena.dtype == torch.float32 and arena.device == torch.device("cpu")
    assert arena.max_batches == 4 and attached == [arena]
    assert arena.full_rows is full_rows
    assert arena.tokens_limit == (96 if full_rows else 2)


def test_actual_registered_root_captures_A_and_B_but_not_graph(monkeypatch):
    from probeep_runtime import test_model_batch_registration as registration

    calls = []

    class Arena:
        def run(self, invoke, *, batch_id, capture_eligible=True, root_shape_key=None):
            calls.append(batch_id)
            return invoke()

    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_FIRST_BATCH", "1")
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_DEFERRED", "1")
    monkeypatch.setattr(owner, "prepare_model_trace", lambda runner, modules: Arena())
    runner, _, mode, _ = registration.setup(monkeypatch)
    mode["arm"] = "deepep"
    assert runner.model.forward(*registration.batch()) == ["legacy"] * 3
    mode["arm"] = "probeep"
    assert runner.model.forward(*registration.batch()) == ["legacy"] * 3
    assert len(calls) == 2 and calls[0] != calls[1]
    mode["capture"] = True
    runner.model.forward(*registration.batch())
    assert len(calls) == 2


def test_registered_root_real_arena_and_last_idle_tick(monkeypatch, tmp_path):
    from probeep_runtime import layer_dump
    from probeep_runtime import test_model_batch_registration as registration

    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_FIRST_BATCH", "1")
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_DEFERRED", "1")
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP", str(tmp_path))
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_TOKENS", "2")
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_MIN_TOKENS", "1")
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_MAX", "16")
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 3)
    events = []
    scheduler_type, receiver_type, _ = classes(events)
    arenas = []
    original_attach = owner.install_scheduler_completion_hooks

    def attach(arena):
        original_attach(arena, scheduler_type, receiver_type)
        arenas.append(arena)

    monkeypatch.setattr(owner, "install_scheduler_completion_hooks", attach)

    def model_factory(states, namespace, partial=False):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList(registration.Moe(n) for n in (1, 4, 9))
                for layer in self.layers:
                    layer.hidden_size = 3
                    layer.top_k = 2
                    layer.w13_weight = torch.nn.Parameter(torch.zeros(1))
                self.layer_calls = 0

            def one_layer(self, values, layer):
                ids = torch.arange(values.shape[0] * 2, dtype=torch.int32).reshape(-1, 2)
                weights = torch.ones_like(ids, dtype=torch.float32) / 2
                meta = lambda: {
                    "variant": mode["arm"],
                    "rank": 3,
                    "layer": layer.layer_id,
                    "batch": namespace["_normal_forward_batch_epoch"],
                    "mode": "CPU_fixture",
                }

                def compute():
                    self.layer_calls += 1
                    return values + layer.layer_id

                def official():
                    return layer_dump.capture_official_call(
                        compute,
                        values,
                        ids,
                        weights,
                        metadata=meta,
                        capture_active=lambda: mode["capture"],
                    )

                return layer_dump.capture_adapter_call(
                    official,
                    values,
                    ids,
                    weights,
                    metadata=meta,
                    capture_active=lambda: mode["capture"],
                )

            def forward(self, input_ids, positions, forward_batch):
                values = torch.arange(input_ids.numel() * 3, dtype=torch.float32).reshape(-1, 3)
                for layer in self.layers:
                    values = self.one_layer(values, layer)
                self.last_result = values
                return values

        return Model()

    monkeypatch.setattr(registration, "loaded_model", model_factory)
    original_prepare = owner.prepare_model_trace

    def prepare(runner, modules):
        runner.dtype = torch.float32
        return original_prepare(runner, modules)

    monkeypatch.setattr(owner, "prepare_model_trace", prepare)
    runner, _, mode, _ = registration.setup(monkeypatch)
    arena = arenas[0]
    pointers = arena.storage_pointers()
    mode["arm"] = "deepep"
    first = runner.model.forward(*registration.batch())
    assert first is runner.model.last_result and runner.model.layer_calls == 3
    assert arena.state == "SEALED" and not list(tmp_path.rglob("*.pt"))
    receiver_type().recv_requests()
    assert arena.state == "FREE" and len(list(tmp_path.rglob("*.pt"))) == 3
    mode["arm"] = "probeep"
    second = runner.model.forward(*registration.batch())
    assert second is runner.model.last_result and runner.model.layer_calls == 6
    assert arena.state == "SEALED"
    scheduler_type().process_batch_result(None, second)
    assert arena.state == "FREE" and arena.written_frames == 2
    assert arena.storage_pointers() == pointers
    comparison = layer_dump.compare_official_batches(
        tmp_path, rank=3, layers=(1, 4, 9), left_batch=1, right_batch=2, require_adapter_entry=True
    )
    assert comparison["first_sampled_divergence"] is None
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_eligibility_uses_global_cpu_counts_not_local_idle_tokens(monkeypatch):
    from enum import IntEnum

    class Padding(IntEnum):
        MAX_LEN = 1

    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_DUMP_MIN_TOKENS", "4")
    batch = SimpleNamespace(global_num_tokens_cpu=[0, 8], dp_padding_mode=Padding.MAX_LEN)
    ids = torch.empty(0, dtype=torch.int64)
    assert owner.root_capture_eligible(ids, ids, batch) is True
    batch.global_num_tokens_cpu = [0, 1]
    assert owner.root_capture_eligible(ids, ids, batch) is False
    batch.global_num_tokens_cpu = torch.ones(2)
    assert owner.root_capture_eligible(ids, ids, batch) is False
