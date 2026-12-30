"""Reconstruct named device events; keep diagnostic steps out of client denominators."""

from __future__ import annotations

import gzip
import json
import re

import numpy as np
import pandas as pd

from verify import BASE, ROOT, data, records, save


def union(events: list, pattern: str) -> tuple:
    intervals = sorted(
        (e["ts"], e["ts"] + e["dur"]) for e in events if re.search(pattern, e["name"])
    )
    end = 0.0
    value = 0.0
    for a, b in intervals:
        value += max(0, b - max(a, end))
        end = max(end, b)
    return len(intervals), value / 1000


def inspect_trace() -> None:
    j = "s22anv11"
    old = "qsa_|causal_conv1d_fwd|fused_gdn_gating"
    patterns = dict(
        embedding="_vocab_parallel_embedding_kernel",
        attention=old,
        rmsnorm="grouped_gemma_rmsnorm_vec8",
        top8="topk_softmax_no_bias_renorm_halfwarp",
        chunk="fused_chunk_gdn_prefill",
        expanded=old + "|fused_chunk_gdn_prefill",
    )
    out = []
    assert (
        "#new-token: 28830,"
        in (data(j, "prefill") / "run.log")
        .read_bytes()
        .decode(errors="replace")
        .split(chr(10))[1372]
    )
    counts = []
    for rank in range(8):
        step = next(
            z for z in records(data(j) / f"q4clock-rank{rank}.jsonl") if z.get("step") == 38
        )
        assert step["arm"] == "C32_32048"
        counts.append(np.array([a["dispatch_expert_rows"] for a in step["ffn"]]))
        (path,) = (ROOT / j / "trace-gpu").glob(f"*-TP-{rank}-EP-{rank}.trace.json.gz")
        with gzip.open(path) as h:
            kernels = [x for x in json.load(h)["traceEvents"] if x.get("cat") == "kernel"]
        row = dict(rank=rank)
        for k, p in patterns.items():
            row[k + "_count"], row[k + "_ms"] = union(kernels, p)
        out.append(row)
    assert (np.array(counts).sum((0, 2)) == 28830 * 8).all()
    df = pd.DataFrame(out)
    save(df, "kernels")
    prev = pd.read_csv(BASE / "assessment/trace.csv")
    np.testing.assert_allclose(df[prev.columns], prev, atol=0.00005)
    x = np.array(list(records(data("s22rnv34") / "shadow.jsonl")))
    valid = x[np.isin(x[:, 7], [1, 2])]
    assert len(valid) == 560
    save(
        pd.DataFrame(
            dict(frame=valid[:, 0], layer=valid[:, 1], us=(valid[:, 6] - valid[:, 5]) / 1e3)
        ),
        "shadow",
    )


if __name__ == "__main__":
    inspect_trace()
