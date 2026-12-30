"""One startup receipt from each actual EP2 worker. No forward_extend patch.

The launch envelope supplies only correlation IDs and expected card numbers.
Cross-check the observed device UUID with the host inventory outside the worker.
The 64 home slots are physical DeepEP IDs, not replica IDs or a Gate trace.
"""
from functools import wraps
import json
import os
from pathlib import Path
import re
import runpy
from sys import float_info
from uuid import UUID


def _need(ok, reason):
    if not ok:
        raise RuntimeError(f"EP2 rank observation: {reason}")


def _identity(raw, decode):
    doc = json.loads(raw)
    _need(isinstance(doc, dict) and set(doc) == {"host", "run_id", "physical_cards"},
          "unexpected launch envelope")
    cards = doc["physical_cards"]
    _need(doc["host"] in (("22",) if decode else ("79", "83"))
          and isinstance(doc["run_id"], str) and re.fullmatch(r"[a-z][a-z0-9-]{5,55}", doc["run_id"])
          and isinstance(cards, list) and len(cards) == 2
          and all(type(c) is int and 0 <= c < 8 for c in cards) and cards[0] < cards[1],
          "invalid run, host or physical cards")
    return doc


def _uuid(raw):
    if isinstance(raw, (bytes, bytearray)) and len(raw) == 16:
        val = UUID(bytes=bytes(raw))
    else:
        val = UUID(str(raw).lower().removeprefix("gpu-"))
    _need(val.int != 0, "empty device UUID")
    return str(val)


def _group(dist, group, expected):
    _need(group is not None and tuple(dist.get_process_group_ranks(group)) == expected
          and dist.get_rank(group) == expected.index(dist.get_rank()), "group membership/order")
    return dist.get_world_size(group)


def _runtime(doc, decode):
    import torch
    import torch.distributed as dist
    from sglang.srt import distributed as par
    from sglang.srt.distributed.parallel_state import get_moe_ep_group, get_tp_group
    from sglang.srt.layers.dp_attention import get_attention_dp_size, get_attention_tp_group
    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.server_args import get_global_server_args

    role = get_global_server_args().disaggregation_mode
    _need(role == ("decode" if decode else "prefill") and get_moe_a2a_backend().is_deepep(),
          "unexpected service role or MoE backend")
    rank = dist.get_rank()
    gpu = torch.musa.current_device()
    _need(type(rank) is int and rank in (0, 1) and type(gpu) is int and gpu == rank,
          "GPU and rank differ")
    ep = get_moe_ep_group().device_group
    sizes = dict(world_size=dist.get_world_size(),
                 tp_size=_group(dist, get_tp_group().device_group, (0, 1)),
                 ep_size=_group(dist, ep, (0, 1)),
                 moe_tp_size=par.get_moe_tensor_parallel_world_size(),
                 attn_tp_size=_group(dist, get_attention_tp_group().device_group, (0, 1)),
                 pp_size=_group(dist, par.get_pp_group().device_group, (rank,)),
                 dp_size=get_attention_dp_size())
    _need(all(type(v) is int for v in sizes.values())
          and tuple(sizes.values()) == (2, 2, 2, 1, 2, 1, 1), "wrong parallel sizes")
    return dict(run_id=doc["run_id"], host=doc["host"], role=role, pid=os.getpid(),
                logical_gpu=gpu, physical_gpu_expected=doc["physical_cards"][gpu],
                gpu_uuid=_uuid(torch.musa.get_device_properties(gpu).uuid),
                rank=rank, ep_rank=dist.get_rank(ep), moe_a2a_backend="deepep", **sizes)


def _bank(owner, dispatch, row):
    import torch
    from sglang.srt.layers.moe.token_dispatcher import deepep

    rank = row["rank"]
    if dispatch is None:
        # HighThroughputExpertRuntime.forward has already executed normal
        # dispatch, compact FFN and combine on its private normal-only buffer.
        buf = owner.buffer
        _need(owner.rank == rank and owner.world == 2 and owner.slots == 80
              and owner.ffn is not None and buf.group is owner.metadata
              and buf.low_latency_mode is False, "not normal prefill")
        weights = owner.home_weights
        shapes = ((64, 768, 2048), (64, 768, 2048), (64, 2048, 768))
        home = owner.home
        mode = "normal"
    else:
        # Observe the typed dispatch result consumed by the BF16 LL kernel.
        buf = deepep.DeepEPBuffer._buffer
        _need(isinstance(dispatch, deepep.DeepEPLLDispatchOutput)
              and dispatch.hidden_states_scale is None and dispatch.hidden_states.ndim == 3
              and dispatch.hidden_states.shape[::2] == (64, 2048)
              and dispatch.hidden_states.dtype == torch.bfloat16
              and owner.moe_ep_rank == rank and owner.num_experts == 128
              and deepep.DeepEPBuffer._dispatch_mode == deepep.DeepEPDispatchMode.LOW_LATENCY
              and buf is not None and buf.low_latency_mode is True, "not BF16 low-latency decode")
        weights = (owner.w13_weight, owner.w2_weight)
        shapes = ((64, 1536, 2048), (64, 2048, 768))
        home = owner.num_local_experts
        mode = "low_latency"
    _need(isinstance(buf, deepep.Buffer) and buf.rank == rank and home == 64
          and _group(torch.distributed, buf.group, (0, 1)) == 2,
          "DeepEP buffer or shard mismatch")
    _need(tuple(tuple(t.shape) for t in weights) == shapes
          and all(t.dtype == torch.bfloat16 and t.device.type == "musa"
                  and t.device.index == row["logical_gpu"] for t in weights), "BF16 shard or device")
    # Contiguous physical slots: the native runtime indexes a home weight
    # by expert % home on the buffer rank expert // home.
    return mode, list(range(buf.rank * home, (buf.rank + 1) * home))


def _emit(row):
    line = ("PROBEEP_EP2_RANK " + json.dumps(row, separators=(",", ":")) + "\n").encode("ascii")
    _need(len(line) <= 1500 and os.write(1, line) == len(line), "incomplete stdout receipt")


_PRICES = ("ms_per_route", "transfer_ms", "route_ms", "control_ms", "rebuild_ms", "min_gain_ms")


def _prices(values):
    _need(type(values) is dict and all(
        type(values.get(k)) in (int, float) and 0 <= values[k] <= float_info.max
        for k in _PRICES) and values["ms_per_route"] > 0,
        "invalid BF16 calibration")
    return {k: values[k] for k in _PRICES}


def _frozen(doc, profile):
    _need(type(profile) is dict and set(profile) == {
        "run_id", "baseline", "sha256", "cards", "uuids", "prices"}
        and profile["run_id"] == doc["run_id"] and profile["baseline"] != doc["run_id"]
        and type(profile["baseline"]) is str and re.fullmatch(r"[a-z][a-z0-9-]{5,55}", profile["baseline"])
        and type(profile["sha256"]) is str and re.fullmatch(r"[0-9a-f]{64}", profile["sha256"]),
        "invalid calibration identity")
    cards, uuids, prices = (profile[k] for k in ("cards", "uuids", "prices"))
    _need(all(type(table) is dict and set(table) in ({"79", "83"}, {"79", "83", "22"})
              for table in (cards, uuids)) and type(prices) is dict and set(prices) == {"79", "83"},
          "invalid calibration hosts")
    for pair in cards.values():
        _need(type(pair) is list and len(pair) == 2 and all(type(i) is int for i in pair)
              and 0 <= pair[0] < pair[1] < 8, "invalid physical card order")
    host = doc["host"]
    _need(cards[host] == doc["physical_cards"]
          and ("MTHREADS_VISIBLE_DEVICES" not in os.environ
               or os.environ["MTHREADS_VISIBLE_DEVICES"] == ",".join(map(str, cards[host]))),
          "different physical card order")
    devices = set()
    for pair in uuids.values():
        _need(type(pair) is list and len(pair) == 2, "missing GPU UUIDs")
        for uid in pair:
            _need(type(uid) is str and re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", uid)
                  and uid == _uuid(uid) and uid not in devices, "invalid or reused GPU UUID")
            devices.add(uid)
    for layers in prices.values():
        _need(type(layers) is list and len(layers) == 48, "incomplete BF16 calibration")
        for layer in layers:
            _need(type(layer) is dict and set(layer) == set(_PRICES), "unexpected BF16 price keys")
            _prices(layer)
    return tuple(uuids[host]), tuple(dict(item) for item in prices[host])


def _apply_prices(owner, row, profile, frozen):
    # The first native forward can already change replica residency. Override
    # only its planning inputs; preserve the measured token-plane diagnostics.
    rank, layer = row["rank"], owner.diagnostic_layer
    _need(type(owner.rank) is int and owner.rank == rank == row["ep_rank"]
          and owner.buffer.rank == rank and owner.world == 2 and owner.home == 64 and owner.slots == 80
          and all(t.device.type == "musa" and t.device.index == rank for t in owner.home_weights)
          and row["gpu_uuid"] == frozen[0][rank], "calibration rank or GPU mismatch")
    measured = _prices(owner.calibration)
    applied = frozen[1][layer]
    owner.calibration.update(applied)
    _need(_prices(owner.calibration) == applied, "calibration update failed")
    return measured


def _confirm_prices(owner, row, profile, frozen, measured):
    layer = owner.diagnostic_layer
    applied = _prices(owner.calibration)
    _need(applied == frozen[1][layer], "calibration changed during first forward")
    receipt = {k: row[k] for k in ("run_id", "host", "pid", "rank", "gpu_uuid", "physical_gpu_expected")}
    receipt.update(baseline=profile["baseline"], sha256=profile["sha256"], layer=layer,
                   measured=measured, applied=applied, phase="after_first_forward")
    line = ("PROBEEP_EP2_PRICES " + json.dumps(receipt, allow_nan=False, separators=(",", ":")) + "\n").encode("ascii")
    _need(len(line) <= 1500 and os.write(1, line) == len(line), "incomplete calibration receipt")


def _watch(cls, name, doc, decode, *, profile=None, boundary=None):
    original = getattr(cls, name)
    _need(not getattr(original, "_ep2_rank_watch", False), "duplicate installation")
    row, seen = {}, set()
    owners = []
    if boundary is not None:
        from weakref import ref
        _need(not decode and profile is not None, "warmup requires calibrated Prefill")
    frozen = _frozen(doc, profile) if not decode and profile is not None else None

    @wraps(original)
    def observe(owner, *args, **kwargs):
        if frozen is not None:
            layer = owner.diagnostic_layer
            _need(type(layer) is int and layer == len(seen) and id(owner) not in seen,
                  "wrong calibration layer order")
            if not seen:
                row.update(_runtime(doc, False))
            measured = _apply_prices(owner, row, profile, frozen)
        result = original(owner, *args, **kwargs)
        layer = owner.layer_id if decode else owner.diagnostic_layer
        _need(type(layer) is int and layer == len(seen) and id(owner) not in seen,
              "incomplete or repeated layer traversal")
        if not seen and frozen is None:
            row.update(_runtime(doc, decode))
        dispatch = (args[0] if args else kwargs["dispatch_output"]) if decode else None
        _need(not decode or dispatch is not None, "missing LL dispatch")
        mode, home = _bank(owner, dispatch, row)
        if not seen:
            row.update(deepep_mode=mode, home_experts=home)
        _need((mode, home) == (row["deepep_mode"], row["home_experts"]), "shard changed")
        if frozen is not None:
            _confirm_prices(owner, row, profile, frozen, measured)
        if boundary is not None:
            owners.append(ref(owner))
        seen.add(id(owner))
        if len(seen) == 48:
            _need(getattr(cls, name) is observe, "observer replaced")
            setattr(cls, name, original)
            _emit(dict(row, observed_layers=len(seen)))
            if boundary is not None:
                boundary(dict(row), tuple(owners), profile)
        return result

    observe._ep2_rank_watch = True
    setattr(cls, name, observe)


def install(*, decode=False):
    doc = _identity(os.environ["R277AB_EP2_RANK_JSON"], decode)
    if decode:
        from sglang.srt.layers.moe.ep_moe.layer import DeepEPMoE
        _watch(DeepEPMoE, "forward_unquantized_deepep_ll", doc, True)
    else:
        from probeep_runtime.musa_prefill import HighThroughputExpertRuntime
        # Use the exact, inventory-verified sibling, never a PYTHONPATH module.
        path = Path(__file__).with_name("ep2_frozen_prices.py")
        profile = None
        if path.exists() or path.is_symlink():
            _need(path.is_file() and not path.is_symlink(), "invalid calibration file")
            profile = runpy.run_path(str(path)).get("PROFILE")
            _need(type(profile) is dict, "missing calibration profile")
        boundary = None
        observer = path.with_name("ep2_warm_boundary.py")
        if profile is not None and (observer.exists() or observer.is_symlink()):
            _need(observer.is_file() and not observer.is_symlink(), "invalid warmup observer")
            boundary = runpy.run_path(str(observer))["install"]
        _watch(HighThroughputExpertRuntime, "forward", doc, False, profile=profile, boundary=boundary)


if __name__ in ("__main__", "__mp_main__"):
    install(decode=True)
    if __name__ == "__main__":
        runpy.run_module("sglang.launch_server", run_name="__main__")
