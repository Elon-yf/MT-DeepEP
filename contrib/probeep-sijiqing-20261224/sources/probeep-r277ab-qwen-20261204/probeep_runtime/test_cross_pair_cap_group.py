"""A lifetime publish budget must cover one legal cross-owner token group."""

from types import SimpleNamespace

import pytest
from musa_normal_group_check import guard_reference

from probeep_runtime.musa_experts import MusaExpertRuntime


def _runtime(topk=8):
    value = MusaExpertRuntime.__new__(MusaExpertRuntime)
    # __new__ bypasses the constructor; retain its real TopK/geometry contract.
    value.topk, value.world, value.home, value.slots, value.rank = topk, 16, 16, 32, 8
    value.metadata = None
    value.cache = SimpleNamespace(weight_version=0)
    value._cross_ready_version = 0
    value._cross_ready_slots = set()
    value._cross_ready_experts = {}
    value._cross_global_ready_experts = {}
    value._cross_posted_pairs = {}
    value._cross_pending_batches = []
    value._cross_published_total = 0
    value._normal_cross_admitted = {(8, expert) for expert in range(topk)}
    return value


def _completed_publish(value, todo):
    # Model only the receipt of a successful copy; todo/budget/guard below are
    # production control logic, not a claim of a CPU transport or GEMM test.
    for destination, slot, expert in todo:
        value._cross_posted_pairs[(destination, slot)] = (expert, 0)
        value._cross_ready_slots.add((destination, slot))
        value._cross_ready_experts[(destination, slot)] = (expert, 0)


def _guarded_routes(value):
    selected = list(range(value.topk))
    proposed = [
        8 * value.slots + value.home + expert
        if (8, value.home + expert) in value._cross_ready_slots
        and value._cross_ready_experts.get((8, value.home + expert)) == (expert, 0)
        else expert
        for expert in selected
    ]
    return guard_reference(
        selected, proposed, home=value.home, slots=value.slots, ranks_per_server=8
    )


def _forward_reuse(value, repetitions=3):
    transfers = [(8, value.home + expert, expert) for expert in range(value.topk)]
    counts, guarded = [], []
    for _ in range(repetitions):
        todo = value._cross_publish_todo(transfers, weight_version=0)
        counts.append(len(todo))
        _completed_publish(value, todo)
        guarded.append(_guarded_routes(value))
    return counts, guarded


@pytest.fixture(autouse=True)
def publish_environment(monkeypatch):
    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", "8")
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_PRICE_PUBLISH", "1")
    monkeypatch.delenv("PROBEEP_CROSS_SERVER_OFF_FILE", raising=False)
    monkeypatch.delenv("PROBEEP_CROSS_SERVER_MAX_PAIRS", raising=False)


@pytest.mark.parametrize("topk", [4, 8])
def test_default_publish_cap_can_complete_one_coherent_topk_cross_group(topk):
    value = _runtime(topk)
    counts, guarded = _forward_reuse(value)
    assert counts == [topk, 0, 0]
    expected = [8 * value.slots + value.home + expert for expert in range(topk)]
    assert guarded == [expected] * 3
    assert len(value._cross_posted_pairs) == len(value._cross_ready_slots) == topk


def test_explicit_three_is_a_lifetime_diagnostic_cap_and_never_forms_top8(monkeypatch):
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_MAX_PAIRS", "3")
    value = _runtime()
    counts, guarded = _forward_reuse(value, repetitions=5)
    assert counts == [3, 0, 0, 0, 0]
    assert len(value._cross_posted_pairs) == len(value._cross_ready_slots) == 3
    assert guarded == [list(range(8))] * 5


@pytest.mark.parametrize("setting,expected", [("0", 8), ("-1", 0), ("-9", 0), ("8", 8)])
def test_explicit_zero_negative_and_positive_caps_keep_existing_meaning(
    monkeypatch, setting, expected
):
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_MAX_PAIRS", setting)
    value = _runtime()
    counts, guarded = _forward_reuse(value)
    assert counts == [expected, 0, 0]
    expected_routes = (
        [8 * value.slots + value.home + expert for expert in range(8)]
        if expected == 8
        else list(range(8))
    )
    assert guarded == [expected_routes] * 3


def test_empty_override_uses_topk_default(monkeypatch):
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_MAX_PAIRS", "")
    value = _runtime()
    assert value._cross_server_pair_cap() == value.topk == 8


def test_default_does_not_bypass_final_admission_or_incomplete_group_guard():
    value = _runtime()
    value._normal_cross_admitted = {(8, expert) for expert in range(3)}
    counts, guarded = _forward_reuse(value)
    assert counts == [3, 0, 0]
    assert guarded == [list(range(8))] * 3


def test_multiowner_cross_groups_still_return_home_even_if_all_slots_are_ready():
    selected = [0, 16, 1, 17, 2, 18, 3, 19]
    proposed = [8 * 32 + 16 + index for index in range(8)]
    assert guard_reference(
        selected, proposed, home=16, slots=32, ranks_per_server=8
    ) == [expert // 16 * 32 + expert % 16 for expert in selected]
