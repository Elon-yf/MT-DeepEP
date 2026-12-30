"""Unit tests for the official-path trace.

The trace exists to make a silent ProbeEP fallback visible.  What must hold:
it is inert without the switch, it prints once per (rank, reason), and it keeps
counting the suppressed repeats so a run can report how often the fallback was
taken.
"""

import json
import pathlib
import sys


def owner_driver():
    from probeep_test_owner import load_owner_module
    return load_owner_module("run_probeep_1p1d_jump")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import official_path_trace as trace  # noqa: E402


def _enable(monkeypatch, value="1"):
    monkeypatch.setenv("PROBEEP_NORMAL_PATH_TRACE", value)
    trace.reset()


def test_inert_without_the_switch(monkeypatch, capsys):
    monkeypatch.delenv("PROBEEP_NORMAL_PATH_TRACE", raising=False)
    trace.reset()
    assert trace.enabled() is False
    assert trace.note("dispatcher_impl", rank=0) is False
    assert capsys.readouterr().out == ""
    assert trace.records() == {}


def test_prints_once_per_rank_and_reason(monkeypatch, capsys):
    _enable(monkeypatch)
    assert trace.note("dispatcher_impl", rank=3, layer=7) is True
    assert trace.note("dispatcher_impl", rank=3, layer=8) is False
    assert trace.note("dispatcher_impl", rank=4, layer=7) is True
    assert trace.note("natural_safe_fallback", rank=3) is True

    lines = [line for line in capsys.readouterr().out.splitlines() if line]
    assert len(lines) == 3
    payloads = [json.loads(line.split(" ", 1)[1]) for line in lines]
    assert [payload["reason"] for payload in payloads] == [
        "dispatcher_impl", "dispatcher_impl", "natural_safe_fallback"]
    assert payloads[0] == {
        "rank": 3, "reason": "dispatcher_impl", "layer": 7, "count": 1}
    assert [payload["rank"] for payload in payloads] == [3, 4, 3]

    counts = {(key[0], key[1]): value["count"] for key, value in trace.records().items()}
    assert counts == {(3, "dispatcher_impl"): 2, (4, "dispatcher_impl"): 1,
                      (3, "natural_safe_fallback"): 1}


def test_reason_and_impl_class_are_recorded(monkeypatch, capsys):
    _enable(monkeypatch)
    trace.note("dispatcher_impl", rank=0, layer=2, impl_class="_SomeImpl")
    payload = json.loads(capsys.readouterr().out.splitlines()[0].split(" ", 1)[1])
    assert payload["impl_class"] == "_SomeImpl"


def test_sync_pairs_cover_all_sealed_runtime_files_in_both_trees():
    driver = owner_driver()

    freeze = json.loads(driver.FREEZE_MANIFEST.read_text())
    pairs = list(driver.sync_pairs())
    targets = {target for _src, target in pairs}
    for rel in freeze["files"]:
        if not rel.startswith("src/deepep-probeep/probeep_runtime/"):
            continue
        name = rel[len("src/deepep-probeep/"):]
        assert f"probeep-cuda/tools/{name}" in targets
        assert f"probeep-cuda/{rel}" in targets


def test_select_prefill_stop_pids_catches_orphan_schedulers_and_control_daemon():
    driver = owner_driver()

    sample_top = """UID PID PPID C STIME TTY TIME CMD
root 100 1 0 10:00 ? 00:00:01 sleep infinity
root 200 1 0 10:01 ? 00:00:05 python3 /work/probeep-cuda/tools/sglang_2x1_launch.py --port 24586
root 201 200 99 10:01 ? 00:10:00 sglang::scheduler_0
root 301 1 99 09:50 ? 00:20:00 sglang::scheduler_7
root 302 1 0 09:50 ? 00:00:02 python3 /work/probeep-cuda/tools/probeep_control_daemon.py --port 24990
root 400 1 0 09:00 ? 00:05:00 python3 /work/probeep-cuda/tools/sglang_2x1_launch.py --port 23457
root 401 400 50 09:00 ? 00:15:00 python3 -m sglang.launch_server --port 23457
"""
    selected, _cmds = driver.select_prefill_stop_pids(sample_top)
    assert selected == [200, 201, 301, 302]


