"""Offline contract for the explicit no-admission fast path trace."""

import json

from probeep_runtime import expert_migration


def test_fast_empty_trace_is_once_per_process_and_opt_in(monkeypatch, capsys):
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_TRACE", "1")
    expert_migration._FAST_EMPTY_TRACE_EMITTED = False

    expert_migration._trace_fast_empty_admission(
        candidate_count=3, world=16, horizon=4)
    expert_migration._trace_fast_empty_admission(
        candidate_count=99, world=16, horizon=8)

    lines = [line for line in capsys.readouterr().out.splitlines() if line]
    assert len(lines) == 1
    prefix, payload = lines[0].split(" ", 1)
    assert prefix == "SGLANG_NORMAL_ADMISSION_FAST_EMPTY"
    assert json.loads(payload) == {
        "candidate_count": 3,
        "mode": "owner_only",
        "reason": "admit_disabled",
        "relief_horizon": 4,
        "world": 16,
    }


def test_fast_empty_trace_is_silent_without_trace_switch(monkeypatch, capsys):
    monkeypatch.delenv("PROBEEP_CROSS_SERVER_TRACE", raising=False)
    expert_migration._FAST_EMPTY_TRACE_EMITTED = False

    expert_migration._trace_fast_empty_admission(
        candidate_count=3, world=16, horizon=4)

    assert capsys.readouterr().out == ""
