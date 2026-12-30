"""Exact native admission memoization belongs only to one model-root forward."""

import copy
from types import SimpleNamespace

import pytest
import torch

from probeep_runtime import native_admission as admission
from probeep_runtime import sglang_prefill as gate


def _payload():
    return {
        "loads": [1024, 0],
        "cost": 0.001,
        "pending": [(1, 0, 512, True)],
        "banks": [{0: 1024}, {2: 0}],
        "optional": None,
    }


def _runtime(function, *, provider=gate.current_normal_root_forward):
    runtime = SimpleNamespace()
    extension = SimpleNamespace(cpu_search_abi=1, run_normal_disjoint_search=function)
    admission.configure_admission(
        runtime, {"ms_per_route": 0.001}, extension, cache_provider=provider
    )
    return runtime


def _backend():
    calls, results = [], []

    def search(payload, *args, **kwargs):
        calls.append((copy.deepcopy(payload), args, kwargs))
        result = {"winner": [1, 0], "state": copy.deepcopy(payload), "gain": 0.5}
        results.append(result)
        return result

    return search, calls, results


def test_two_layer_runtime_wrappers_share_exact_search_only_in_same_root():
    function, calls, _ = _backend()
    first, second = _runtime(function), _runtime(function)
    payload = _payload()
    assert gate.current_normal_root_forward() is None
    with gate.normal_root_forward_scope(SimpleNamespace()) as root:
        assert root.admission_search_cache is None
        expected = first.normal_admission_search(payload)
        assert root.admission_search_cache is not None
        actual = second.normal_admission_search(copy.deepcopy(payload))
        assert actual == expected and actual is not expected
        assert len(calls) == 1
    with gate.normal_root_forward_scope(SimpleNamespace()) as next_root:
        assert next_root is not root and next_root.admission_search_cache is None
        assert second.normal_admission_search(payload) == expected
        assert len(calls) == 2
    assert gate.current_normal_root_forward() is None


@pytest.mark.parametrize(
    "change", ["loads", "cost", "pending", "banks", "optional", "extra"]
)
def test_every_native_payload_field_changes_the_key(change):
    function, calls, _ = _backend()
    runtime = _runtime(function)
    payload, changed = _payload(), _payload()
    if change == "loads":
        changed[change][0] += 1
    elif change == "cost":
        changed[change] = 0.0010000000000000002
    elif change == "pending":
        changed[change][0] = (1, 0, 511, True)
    elif change == "banks":
        changed[change][1][2] = 1
    elif change == "optional":
        changed[change] = False
    else:
        changed[change] = "included"
    with gate.normal_root_forward_scope(SimpleNamespace()):
        runtime.normal_admission_search(payload)
        runtime.normal_admission_search(changed)
        runtime.normal_admission_search(copy.deepcopy(payload))
        assert len(calls) == 2


@pytest.mark.parametrize(
    "left,right",
    [
        (0.0, -0.0),
        (1, True),
        (1, 1.0),
        ([1, 2], (1, 2)),
        ([1, 2], [2, 1]),
        ({0: 1, 2: 3}, {2: 3, 0: 1}),
        ({0: 1}, {False: 1}),
        (None, "None"),
    ],
)
def test_key_preserves_signed_zero_types_and_sequence_or_mapping_order(left, right):
    function, calls, _ = _backend()
    runtime = _runtime(function)
    with gate.normal_root_forward_scope(SimpleNamespace()):
        runtime.normal_admission_search({"value": left})
        runtime.normal_admission_search({"value": right})
        runtime.normal_admission_search({"value": copy.deepcopy(left)})
        assert len(calls) == 2


def test_input_and_native_or_hit_output_mutations_do_not_alias_cached_result():
    function, calls, results = _backend()
    runtime = _runtime(function)
    payload = _payload()
    original = copy.deepcopy(payload)
    with gate.normal_root_forward_scope(SimpleNamespace()):
        first = runtime.normal_admission_search(payload)
        pristine = copy.deepcopy(first)
        first["winner"][0] = -999
        results[0]["state"]["loads"][0] = -111
        payload["loads"][0] += 1
        changed = runtime.normal_admission_search(payload)
        assert changed["state"] == payload
        hit = runtime.normal_admission_search(original)
        assert hit == pristine
        hit["winner"].append(8)
        hit["state"]["pending"].clear()
        assert runtime.normal_admission_search(original) == pristine
        assert len(calls) == 2


def test_non_plain_native_result_cannot_enter_serialized_frame_cache():
    class Opaque:
        def __reduce__(self):
            raise AssertionError("custom native output must not be serialized")

    cache = admission._NormalAdmissionSearchCache()
    def backend(_):
        return {"opaque": Opaque()}
    a = cache.run(backend, b"same", {})
    b = cache.run(backend, b"same", {})
    assert a["opaque"] is not b["opaque"] and not cache.entries


def test_same_root_keeps_backend_function_identities_separate():
    first_function, first_calls, _ = _backend()
    second_function, second_calls, _ = _backend()
    first, second = _runtime(first_function), _runtime(second_function)
    with gate.normal_root_forward_scope(SimpleNamespace()):
        for _ in range(2):
            first.normal_admission_search(_payload())
            second.normal_admission_search(_payload())
        assert len(first_calls) == len(second_calls) == 1


def test_lru_has_64_entries_and_a_hit_refreshes_recency():
    function, calls, _ = _backend()
    runtime = _runtime(function)
    with gate.normal_root_forward_scope(SimpleNamespace()):
        for index in range(64):
            runtime.normal_admission_search({"index": index})
        assert len(calls) == 64
        runtime.normal_admission_search({"index": 0})
        runtime.normal_admission_search({"index": 64})
        runtime.normal_admission_search({"index": 0})
        assert len(calls) == 65
        runtime.normal_admission_search({"index": 1})
        assert len(calls) == 66
        runtime.normal_admission_search({"index": 64})
        assert len(calls) == 66


@pytest.mark.parametrize("extra", ["positional", "keyword"])
def test_audit_extra_arguments_bypass_memo_and_reach_same_native_backend(extra):
    function, calls, _ = _backend()
    runtime = _runtime(function)
    with gate.normal_root_forward_scope(SimpleNamespace()) as root:
        for _ in range(2):
            if extra == "positional":
                runtime.normal_admission_search(_payload(), True)
            else:
                runtime.normal_admission_search(_payload(), audit=True)
        assert len(calls) == 2
        assert all(
            args == (True,) if extra == "positional" else kwargs == {"audit": True}
            for _, args, kwargs in calls
        )
        assert root.admission_search_cache is None


def test_tensor_payload_is_uncacheable_without_reading_or_converting_it(monkeypatch):
    tensor = torch.empty(2, device="meta")
    calls = []

    def forbidden(*args, **kwargs):
        pytest.fail("cache attempted a tensor read/conversion")

    def function(payload):
        assert payload["tensor"] is tensor
        calls.append(payload)
        return {"same_backend": True}

    for name in ("cpu", "tolist", "item", "numpy", "__array__"):
        monkeypatch.setattr(torch.Tensor, name, forbidden)
    runtime = _runtime(function)
    with gate.normal_root_forward_scope(SimpleNamespace()) as root:
        payload = {"tensor": tensor}
        assert runtime.normal_admission_search(payload) == {"same_backend": True}
        runtime.normal_admission_search(payload)
        assert len(calls) == 2 and root.admission_search_cache is None


def test_unscoped_and_default_configuration_use_direct_native_backend():
    function, calls, _ = _backend()
    runtime = _runtime(function)
    runtime.normal_admission_search(_payload())
    runtime.normal_admission_search(_payload())
    assert len(calls) == 2
    direct = SimpleNamespace()
    admission.configure_admission(
        direct,
        {"ms_per_route": 0.001},
        SimpleNamespace(cpu_search_abi=1, run_normal_disjoint_search=function),
    )
    assert direct.normal_admission_search is function
    with gate.normal_root_forward_scope(SimpleNamespace()) as root:
        direct.normal_admission_search(_payload())
        direct.normal_admission_search(_payload())
        assert len(calls) == 4 and root.admission_search_cache is None


def test_native_error_is_not_cached_and_root_scope_cleans_up_on_error():
    error = RuntimeError("actual native search failed")
    calls = []

    def function(payload):
        calls.append(payload)
        if len(calls) < 3:
            raise error
        return {"success": [3]}

    runtime = _runtime(function)
    with (
        pytest.raises(RuntimeError, match="actual native search failed"),
        gate.normal_root_forward_scope(SimpleNamespace()),
    ):
        with pytest.raises(RuntimeError) as raised:
            runtime.normal_admission_search(_payload())
        assert raised.value is error
        runtime.normal_admission_search(_payload())
    assert gate.current_normal_root_forward() is None
    with gate.normal_root_forward_scope(SimpleNamespace()):
        assert runtime.normal_admission_search(_payload()) == {"success": [3]}
        runtime.normal_admission_search(_payload())
    assert len(calls) == 3


def test_nested_root_rejection_preserves_outer_cache_and_next_root_is_fresh():
    function, calls, _ = _backend()
    runtime = _runtime(function)
    batch = SimpleNamespace()
    with gate.normal_root_forward_scope(batch) as root:
        runtime.normal_admission_search(_payload())
        with (
            pytest.raises(RuntimeError, match="cannot be nested"),
            gate.normal_root_forward_scope(SimpleNamespace()),
        ):
            pytest.fail("nested root accepted")
        assert gate.current_normal_root_forward() is root
        runtime.normal_admission_search(_payload())
        assert len(calls) == 1
    assert gate.current_normal_root_forward() is None
    with gate.normal_root_forward_scope(batch):
        runtime.normal_admission_search(_payload())
        assert len(calls) == 2


@pytest.mark.parametrize("abi", [None, 0, True, 2])
def test_bad_abi_does_not_partially_replace_configured_search_or_costs(abi):
    function, _, _ = _backend()
    runtime = _runtime(function)
    before = runtime.normal_admission, runtime.normal_admission_search
    with pytest.raises(RuntimeError, match="requires planner CPU search ABI 1"):
        admission.configure_admission(
            runtime,
            {"ms_per_route": 9.0},
            SimpleNamespace(
                cpu_search_abi=abi, run_normal_disjoint_search=lambda state: None
            ),
            cache_provider=gate.current_normal_root_forward,
        )
    assert runtime.normal_admission is before[0]
    assert runtime.normal_admission_search is before[1]


@pytest.mark.parametrize("kind", ["dict_subclass", "opaque_object"])
def test_non_builtin_payload_values_bypass_without_user_defined_coercion(kind):
    class NonBuiltinDict(dict):
        def items(self):
            pytest.fail("cache inspected unsupported dict subclass")

    class Opaque:
        def __iter__(self):
            pytest.fail("cache iterated unsupported object")

        def __float__(self):
            pytest.fail("cache converted unsupported object")

        def __hash__(self):
            raise AssertionError("cache hashed unsupported object")

    value = NonBuiltinDict(value=1) if kind == "dict_subclass" else Opaque()
    calls = []

    def function(payload):
        assert payload["value"] is value
        calls.append(payload)
        return {"same_native_backend": True}

    runtime = _runtime(function)
    with gate.normal_root_forward_scope(SimpleNamespace()) as root:
        for _ in range(2):
            assert runtime.normal_admission_search({"value": value}) == {
                "same_native_backend": True
            }
        assert len(calls) == 2 and root.admission_search_cache is None


@pytest.mark.parametrize("kind", ["list", "dict"])
def test_cyclic_builtin_payload_bypasses_cache_without_recursing_forever(kind):
    value = [] if kind == "list" else {}
    if kind == "list":
        value.append(value)
    else:
        value["cycle"] = value
    calls = []

    def function(payload):
        assert payload["value"] is value
        calls.append(payload)
        return {"native": True}

    runtime = _runtime(function)
    with gate.normal_root_forward_scope(SimpleNamespace()) as root:
        runtime.normal_admission_search({"value": value})
        runtime.normal_admission_search({"value": value})
        assert len(calls) == 2 and root.admission_search_cache is None


def test_repeated_shared_child_is_cacheable_when_payload_has_no_cycle():
    function, calls, _ = _backend()
    runtime = _runtime(function)
    child = {"counts": [7, 9]}
    with gate.normal_root_forward_scope(SimpleNamespace()) as root:
        payload = {"first": child, "second": child}
        expected = runtime.normal_admission_search(payload)
        assert runtime.normal_admission_search(copy.deepcopy(payload)) == expected
        assert len(calls) == 1
        assert root.admission_search_cache.report() == {
            "scope": "current_model_forward_pure_host_search",
            "hits": 1,
            "misses": 1,
            "entries": 1,
            "capacity": 64,
        }


@pytest.mark.parametrize("kind", ["opaque", "dict_subclass"])
def test_pickle_protocol_hooks_are_never_called_for_unsupported_payloads(kind):
    class ReductionGuard:
        def __reduce__(self):
            pytest.fail("cache executed an unsupported object's __reduce__")

        def __reduce_ex__(self, protocol):
            pytest.fail("cache executed an unsupported object's __reduce_ex__")

    class GuardedDict(ReductionGuard, dict):
        pass

    value = ReductionGuard() if kind == "opaque" else GuardedDict(value=1)
    calls = []

    def function(payload):
        assert payload["opaque"] is value
        calls.append(payload)
        return {"same_native_backend": True}

    runtime = _runtime(function)
    with gate.normal_root_forward_scope(SimpleNamespace()) as root:
        payload = {"loads": [7, 9], "opaque": value}
        for _ in range(2):
            assert runtime.normal_admission_search(payload) == {
                "same_native_backend": True
            }
        assert len(calls) == 2
        assert all(call is payload for call in calls)
        assert root.admission_search_cache is None
