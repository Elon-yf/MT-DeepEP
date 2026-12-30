import torch

from probeep_runtime import layer_dump


def test_dispatch_stage_dump_is_opt_in_and_bounded(tmp_path, monkeypatch):
    plan = {
        "target": tmp_path / "official.pt",
        "info": {"variant": "deepep", "rank": 3, "layer": 45, "batch": 17},
        "shape": [4, 8],
        "route_shape": [4, 2],
        "start": 0,
        "end": 4,
        "hash_scope": "full_logical_tensor",
    }
    token = layer_dump._adapter_entry.set({"plan": plan})
    try:
        monkeypatch.setenv("PROBEEP_NORMAL_DISPATCH_DUMP", "1")
        monkeypatch.setenv("PROBEEP_NORMAL_DISPATCH_DUMP_BYTES", "1024")
        payload = (torch.arange(32, dtype=torch.float16).reshape(4, 8),
                   torch.ones((4, 2), dtype=torch.int32))
        layer_dump.observe_dispatch_stage("dispatch_a", payload)
    finally:
        layer_dump._adapter_entry.reset(token)
    saved = torch.load(tmp_path / "official.dispatch_a.pt", weights_only=False)
    assert saved["stage"] == "dispatch_a"
    assert saved["hash_scope"] == "full_logical_tensor"
    assert saved["payload"]["items"][0][1]["captured"] is True
    assert saved["payload"]["items"][1][1]["dtype"] == "int32"


def test_dispatch_stage_dump_does_not_traverse_handles(tmp_path, monkeypatch):
    class Payload:
        recv_x = torch.ones((2, 3), dtype=torch.bfloat16)
        recv_topk_idx = torch.zeros((2, 2), dtype=torch.int64)
        recv_topk_weights = torch.ones((2, 2), dtype=torch.float32)
        handle = object()

    plan = {
        "target": tmp_path / "official.pt",
        "info": {"variant": "probeep", "rank": 1, "layer": 7, "batch": 19},
        "shape": [2, 3], "route_shape": [2, 2], "start": 0, "end": 2,
    }
    token = layer_dump._adapter_entry.set({"plan": plan})
    try:
        monkeypatch.setenv("PROBEEP_NORMAL_DISPATCH_DUMP", "1")
        layer_dump.observe_dispatch_stage("dispatch_b", Payload())
    finally:
        layer_dump._adapter_entry.reset(token)
    saved = torch.load(tmp_path / "official.dispatch_b.pt", weights_only=False)
    assert "handle" not in saved["payload"]["items"]
    assert saved["payload"]["items"]["recv_x"]["captured"] is True
