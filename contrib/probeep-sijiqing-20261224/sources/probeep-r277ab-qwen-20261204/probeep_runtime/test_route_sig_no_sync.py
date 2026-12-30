"""Keep the existing G1 compacted digest without per-layer dynamic indexing."""

import pytest
import torch

from probeep_runtime import sglang_prefill as prefill


@pytest.fixture(autouse=True)
def reset_signature(monkeypatch):
    monkeypatch.setattr(
        prefill,
        "_ROUTE_SIG_STATE",
        dict(batch=None, layers=0, count=0, acc=None, acc2=None, accw=None),
    )


def reference(ids):
    values = [int(value) for value in ids.reshape(-1).tolist() if value >= 0]
    return (
        sum(values),
        sum(value * value for value in values),
        sum(position * value for position, value in enumerate(values)),
        len(values),
        int(bool(values)),
    )


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("kind", ["empty", "masked", "all_invalid", "all_valid", "random"])
def test_fixed_shape_components_match_existing_compacted_digest(dtype, kind):
    if kind == "empty":
        ids = torch.empty(0, 8, dtype=dtype)
    elif kind == "masked":
        ids = torch.tensor([[-1, 4, -2, 0], [7, -1, 8, -1]], dtype=dtype)
    elif kind == "all_invalid":
        ids = torch.full((17, 8), -1, dtype=dtype)
    elif kind == "all_valid":
        ids = torch.arange(136, dtype=dtype).reshape(17, 8)
    else:
        ids = torch.randint(
            -2, 256, (17, 8), generator=torch.Generator().manual_seed(91), dtype=dtype
        )
    expected = reference(ids)
    result = prefill.route_sig_components(ids)
    if ids.numel() == 0:
        assert result is None
    else:
        assert tuple(int(value) for value in result) == expected


def test_accumulation_has_no_scalar_or_host_read(monkeypatch):
    ids = torch.tensor([[1, -1, 2], [-1, 0, 3]])

    def forbidden(*args, **kwargs):
        raise AssertionError("route signature hot path must not read device data")

    with monkeypatch.context() as patch:
        for name in ("item", "tolist", "cpu", "numpy", "nonzero", "__bool__"):
            patch.setattr(torch.Tensor, name, forbidden)
        prefill.route_sig_accumulate(ids)
        prefill.route_sig_accumulate(ids)
    assert isinstance(prefill._ROUTE_SIG_STATE["count"], torch.Tensor)
    assert int(prefill._ROUTE_SIG_STATE["count"]) == 8


def test_batch_flush_keeps_all_old_fields_and_masked_layer_semantics(capsys):
    inputs = [torch.tensor([[3, -1, 1]]), torch.full((2, 3), -1), torch.tensor([[2, 0, -1]])]
    expected = tuple(sum(row[index] for row in map(reference, inputs)) for index in range(5))
    for ids in inputs:
        prefill.route_sig_accumulate(ids)
    result = prefill.route_sig_flush(23, "probeep", 4)
    assert (
        result["sum"],
        result["sumsq"],
        result["weighted"],
        result["count"],
        result["layers"],
    ) == expected
    assert result["batch"] == 23 and result["rank"] == 4
    assert capsys.readouterr().out.startswith("SGLANG_NORMAL_ROUTE_SIG ")
    assert prefill._ROUTE_SIG_STATE["acc"] is None
    assert prefill._ROUTE_SIG_STATE["count"] == 0


def test_all_invalid_batch_does_not_emit_fabricated_signature(capsys):
    prefill.route_sig_accumulate(torch.full((3, 8), -1))
    assert prefill.route_sig_flush(9, "probeep", 0) is None
    assert capsys.readouterr().out == ""
    assert prefill._ROUTE_SIG_STATE["acc"] is None


def test_weighted_digest_still_distinguishes_permutations():
    left = prefill.route_sig_components(torch.tensor([[1, -1, 2, 3]]))
    right = prefill.route_sig_components(torch.tensor([[3, -1, 2, 1]]))
    assert int(left[0]) == int(right[0]) and int(left[1]) == int(right[1])
    assert int(left[2]) != int(right[2])
