"""Freeze the installed G18 A layout, replay it through the native D updater.

Call prepare(arm, manager, ep, current, target) between native layout computation
(A only, use None for D) and the native weight updater. Call verify(arm, manager,
ep, current) just after incrementing _completed_rebalances, before policy.bind.
All EP ranks must participate in both calls. Q4_LAYOUT_FILE is a new absolute
.npz path on A and the same read-only artifact on D; D pins Q4_LAYOUT_SHA256.
No forward hook, model weights, or pickle payloads are involved.
"""
import hashlib
import io
import os
from pathlib import Path
import re
import tempfile

import numpy as np

EP, LAYERS, LOGICAL, SLOTS = 8, 40, 256, 280
FORMAT = "q4-ep8-dynamic-v1"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _cpu(tensor):
    return tensor.detach().cpu().numpy()


def _validate(p, q, valid):
    """Return both maps with only trailing all-padding columns removed."""
    _require(all(x.dtype in (np.int32, np.int64) for x in (p, q, valid)),
             "maps and counts must be signed int32 or int64")
    _require(p.shape == (LAYERS, SLOTS) and valid.shape == (LAYERS, LOGICAL)
             and q.ndim == 3 and q.shape[:2] == valid.shape and 1 <= q.shape[2] <= SLOTS,
             "invalid layout dimensions")
    _require(p.min() >= 0 and p.max() < LOGICAL, "invalid logical expert")
    _require(valid.min() >= 1 and valid.max() <= min(q.shape[2], SLOTS - LOGICAL + 1),
             "missing expert or invalid replica count")
    width = int(valid.max())
    _require(np.all(q[:, :, width:] == -1), "nonempty trailing candidates")
    q = q[:, :, :width]
    mask = np.arange(width) < valid[:, :, None]
    _require(np.all(q[~mask] == -1), "noncontiguous candidate padding")
    # Every physical slot occurs precisely once and maps back to its owner.
    _require(np.all(valid.sum(axis=1) == SLOTS), "replica counts do not cover 280 slots")
    ids = q[mask].reshape(LAYERS, SLOTS)
    _require(np.all(np.sort(ids, axis=1) == np.arange(SLOTS)), "missing or duplicate slot")
    logical_ids = np.nonzero(mask)[1].reshape(LAYERS, SLOTS)
    _require(np.array_equal(np.take_along_axis(p, ids, axis=1), logical_ids),
             "inconsistent inverse mapping")
    return p, q, valid


def _tables(meta):
    _require(meta.ep_size == EP and meta.logical_to_rank_dispatch_physical_map is None,
             "expected dynamic EP8 layout")
    p, q, valid = (_cpu(meta.physical_to_logical_map_cpu),
                   _cpu(meta.logical_to_all_physical_map_cpu),
                   _cpu(meta.logical_to_all_physical_map_num_valid))
    _require(q.shape == (LAYERS, LOGICAL, SLOTS), "invalid native padded layout")
    for host, tensor in ((p, meta.physical_to_logical_map),
                         (q, meta.logical_to_all_physical_map)):
        device = _cpu(tensor)
        _require(host.dtype == device.dtype and np.array_equal(host, device),
                 "CPU/device map mismatch")
    return _validate(p, q, valid)


def _digest(tables):
    # Native update copies into existing graph-visible storage; int32 -> int64
    # promotion must not change the logical identity or the candidate order.
    h = hashlib.sha256(FORMAT.encode())
    for t in tables:
        h.update(np.asarray(t, dtype="<i8").tobytes())
    return h.hexdigest()


def _pack(tables):
    p, q, valid = tables
    buf = io.BytesIO()
    np.savez(buf, format=FORMAT, physical_to_logical_map=p,
             logical_to_all_physical_map=q, num_valid=valid)
    return buf.getvalue()


def _unpack(payload, expected):
    _require(re.fullmatch("[a-f0-9]{64}", expected) and _sha(payload) == expected,
             "missing or mismatched layout file SHA256")
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        _require(sorted(data.files) == sorted(("format", "physical_to_logical_map",
                 "logical_to_all_physical_map", "num_valid")) and data["format"].item() == FORMAT,
                 "invalid G18 layout format")
        return _validate(data["physical_to_logical_map"],
                         data["logical_to_all_physical_map"], data["num_valid"])


def _publish(path, payload):
    # Atomic link, never replace a previous run, even in a competing writer race.
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(payload)
        f.flush()
        os.fchmod(f.fileno(), 0o444)
        os.fsync(f.fileno())
        os.link(f.name, path)
    _require(path.read_bytes() == payload, "layout publication readback mismatch")


def _agree(ep, stage, work):
    """Exchange local errors as well as signatures before the next collective."""
    import torch.distributed as dist
    rank, group = ep.rank_in_group, ep.cpu_group
    _require(dist.get_world_size(group) == EP, "expected eight CPU group ranks")
    try:
        _require(list(ep.ranks) == list(range(EP)) and dist.get_rank(group) == rank
                 and dist.get_backend(group) == "gloo", "unexpected EP group")
        result, signature = work()
        record = (rank, stage, signature, None)
    except Exception as exc:
        record = (rank, stage, None, f"{type(exc).__name__}: {exc}")
    records = [None] * EP
    dist.all_gather_object(records, record, group=group)
    for i, (source, phase, sig, error) in enumerate(records):
        _require(source == i and phase == stage, "layout rank or stage mismatch")
        if error is not None:
            raise RuntimeError(f"G18 {stage} failed on rank {i}: {error}")
    _require(all(r[2] == record[2] for r in records), f"G18 {stage} rank disagreement")
    return result


def _restore(current, tables):
    import torch
    p, q, _ = tables
    device = current.physical_to_logical_map.device
    return type(current)._init_raw(
        ep_size=EP, physical_to_logical_map=torch.from_numpy(p).to(device),
        logical_to_all_physical_map=torch.from_numpy(q).to(device))


def _check(arm, manager, count):
    _require(arm in ("A", "D") and manager._manual_once and manager._once_state == "running"
             and manager._completed_rebalances == count, "expected manual-once native rebalance")
    path = Path(os.environ["Q4_LAYOUT_FILE"])
    _require(path.is_absolute() and path.suffix == ".npz", "need absolute Q4_LAYOUT_FILE.npz")
    return path


def prepare(arm, manager, ep, current, target=None):
    """Return the native target to pass to iter_update_expert_location_with_recovery."""
    def local():
        path = _check(arm, manager, 0)
        _require(not hasattr(manager, "_q4_pending_layout"), "duplicate prepare")
        _require(current.ep_size == EP and current.logical_to_rank_dispatch_physical_map is None,
                 "expected native dynamic EP8")
        initial = _cpu(current.physical_to_logical_map_cpu)
        _require(initial.shape == (LAYERS, SLOTS) and
                 np.all(initial == np.arange(SLOTS) % LOGICAL), "expected trivial initial layout")
        pin = os.environ.get("Q4_LAYOUT_SHA256", "")
        if arm == "A":
            _require(not pin and not os.path.lexists(path) and path.parent.is_dir(),
                     "A requires a new, unpinned snapshot path")
            result = target
            tables = _tables(result)
        else:
            _require(target is None, "D must not compute a second target")
            tables = _unpack(path.read_bytes(), pin)
            result = _restore(current, tables)
            _require(_digest(_tables(result)) == _digest(tables), "restored target differs")
        signature = (arm, str(path), pin, _digest(tables), _sha(initial.tobytes()))
        return (result, signature), signature

    result, signature = _agree(ep, "prepare", local)
    manager._q4_pending_layout = signature
    return result


def verify(arm, manager, ep, current):
    """Check actual installed maps on all ranks and publish only a verified A."""
    def local():
        path = _check(arm, manager, 1)
        saved_arm, saved_path, pin, expected, _ = manager._q4_pending_layout
        _require((arm, str(path)) == (saved_arm, saved_path), "changed arm or path")
        tables = _tables(current)
        actual = _digest(tables)
        _require(actual == expected, "installed layout differs from prepared target")
        payload = _pack(tables)
        file_sha = _sha(payload)
        if arm == "D":
            _require(file_sha == pin, "D installed layout bytes differ from A")
        sig = (arm, str(path), file_sha, actual, _sha(tables[0].tobytes()))
        return (path, payload, sig), sig

    path, payload, sig = _agree(ep, "installed", local)
    _, _, file_sha, maps_sha, p_sha = sig
    if arm == "A":
        def publish():
            if ep.rank_in_group == 0:
                _publish(path, payload)
            return None, sig

        _agree(ep, "publish", publish)
    del manager._q4_pending_layout
    print(f"Q4_FROZEN arm={arm} epoch=1 rank={ep.rank_in_group} file_sha256={file_sha} "
          f"maps_sha256={maps_sha} p2l_sha256={p_sha}", flush=True)
    return file_sha
