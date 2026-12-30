"""Rebuild matched client, clock and conditional TTFT evidence from the local archive."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
ROOT = Path(
    os.environ.get(
        "PROBEEP_ARCHIVE",
        str(
            Path.home()
            / ".codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew"
        ),
    )
)
PREV = ROOT / "m64-probe-20261222"
U, T, F, R, A, B, S, V, W = (
    "s22anv2 s22anv12 s22rnv12 s22rnv24 s22anv24 s21a100v4 s22a100v12 s21r100v4 s22r100v12".split()
)
ARMS = [U, T, F, R, A, B, S, V, W]
ORDERS = [(U, T), (T, F), (U, F), (T, A), (A, R), (B, V), (S, W), (B, S)]
SLICES = ["1", "8", "32", "all"]
NAMES = ["db", "D", "F", "cb", "C", "M"]


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def records(path: Path) -> Iterator:
    with path.open() as h:
        for line in h:
            yield json.loads(line)


def data(job: str, kind: str = "data") -> Path:
    return ROOT / job / "mirror" / f"q4f6{job[3]}-{kind}"


def save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT / (name + ".csv"), index=False, float_format="%.9f")


def clients(job: str) -> pd.DataFrame:
    d = pd.DataFrame(
        r for r in records(data(job) / "client.jsonl") if r.get("phase", "").startswith("C")
    )
    assert len(d) == d.id.nunique() == 512
    d["c"] = d.phase.str.extract("C([0-9]+)_")[0]
    assert d.c.value_counts().to_dict() == {"32": 256, "8": 192, "1": 64}
    assert (d.ttft_ms > 0).all() and (d.e2e_ms >= d.ttft_ms).all()
    d["ok"] = d.output.str.strip() == d.answer
    return d.set_index(["phase", "id", "body_sha256", "prompt_sha256"]).sort_index()


def group(df: pd.DataFrame, c: str) -> pd.DataFrame:
    return df if c == "all" else df[df.c == c]


def compare(fr: pd.DataFrame) -> None:
    summary = []
    cs = {j: clients(j) for j in ARMS}
    for x, y in ORDERS:
        for c in SLICES:
            a, b = [group(cs[j], c) for j in (x, y)]
            assert a.index.equals(b.index) and a.answer.equals(b.answer)
            assert a.prompt_tokens.equals(b.prompt_tokens)
            t = a.ttft_ms - b.ttft_ms
            row = dict(
                ref=x,
                job=y,
                c=c,
                n=len(a),
                before=a.ttft_ms.mean(),
                after=b.ttft_ms.mean(),
                saved=t.mean(),
                pct=t.mean() * 100 / a.ttft_ms.mean(),
                faster=sum(t > 0),
                p95_a=a.ttft_ms.quantile(0.95, interpolation="higher"),
                p95_b=b.ttft_ms.quantile(0.95, interpolation="higher"),
                changed=sum(a.output != b.output),
                lost=sum(a.ok & ~b.ok),
                won=sum(~a.ok & b.ok),
                ok_a=a.ok.sum(),
                ok_b=b.ok.sum(),
            )
            for j, side in [(x, "a"), (y, "b")]:
                block = group(fr[fr.job == j], c)
                for field in NAMES:
                    row[field + side] = block[field].sum() * 1000 / block.tokens.sum()
            for field in NAMES:
                row[field + "_pct"] = 100 * (1 - row[field + "b"] / row[field + "a"])
            if x in [B, S]:
                for metric in ("lost", "won", "ok_a", "ok_b"):
                    row[metric] = pd.NA
            summary.append(row)
    save(pd.DataFrame(summary), "comparison")


def clocks(job: str, rank: int) -> dict:
    rows = [x for x in records(data(job) / f"q4clock-rank{rank}.jsonl") if "ffn" in x]
    assert len(rows) == 48
    out = {(x["arm"], x["step"]): x for x in rows}
    assert len(out) == 48
    return out


def read_frame(q: list, meta: dict, job: str) -> tuple:
    n = meta["tokens"]
    for i, z in enumerate(q):
        assert z["rank"] == i and z["world"] == 8 and z["epoch"] == 1
        assert z["stages"] == [
            "dispatch_barrier",
            "dispatch",
            "expert_interval",
            "combine_barrier",
            "combine",
        ]
    ts = np.array([x["times_ms"] for x in q])
    times = np.concatenate([ts, np.array([x["moe_inclusive_ms"] for x in q])[:, :, None]], axis=-1)
    assert times.shape == (8, 40, 6) and np.isfinite(times).all() and np.min(times) >= 0
    ffn = [r["ffn"] for r in q]
    assert all(z["runner_returned"] and z["runner"] == "triton" for a in ffn for z in a)
    tile = {k for a in ffn for z in a for k in z["block_size_m"]}
    assert tile == {64 if job in [U, B, V] else 128}, (job, tile)
    rows = np.array([[z["dispatch_expert_rows"] for z in a] for a in ffn])
    recv = np.array([[z["recv_rows"] for z in a] for a in ffn])
    assert rows.shape == (8, 40, 35) and np.all(rows.sum((0, 2)) == 8 * n)
    return times, rows, recv, tile.pop()


def get_job(job: str) -> tuple:
    m = load(ROOT / job / "measure.json")
    q = [clocks(job, i) for i in range(8)]
    log = (data(job, "prefill") / "run.log").read_text(errors="replace").splitlines()
    ss = m["samples"]
    assert len(ss) == 48 and len(set((s["pool"], s["clock_step"]) for s in ss)) == 48
    out = []
    for s in ss:
        key = s["pool"], s["clock_step"]
        assert f"#new-token: {s['tokens']}," in log[s["batch_line"] - 1]
        z = [c[key] for c in q]
        assert all(a["layout_sha256"] == m["audit"]["layout_sha256"] for a in z)
        t, r, v, tile = read_frame(z, s, job)
        agg = t.sum(1)
        row = dict(
            job=job,
            pool=key[0],
            step=key[1],
            c=key[0].split("_")[0][1:],
            tokens=s["tokens"],
            line=s["batch_line"],
            tile=tile,
            layout=z[0]["layout_sha256"],
            sample=z[0]["sample"],
        )
        row.update(zip(NAMES, agg.mean(0)))
        for k, k0 in zip(
            NAMES,
            [
                "dispatch_barrier",
                "dispatch",
                "expert_interval",
                "combine_barrier",
                "combine",
                "moe_inclusive",
            ],
        ):
            assert abs(s[k0] - row[k]) < 1e-4, (k, s[k0], row[k])
        out.append((row, t, r, v))
    return out, log


def envelopes(g: pd.DataFrame, lens: list) -> tuple:
    """Bound unfinished prompts: each step leaves at most one partial prompt."""
    n = len(lens)
    states = [{n}]
    edges = []
    processed = 0
    for s in g.itertuples():
        processed += s.tokens
        edge = []
        for left in states[-1]:
            if left < s.queue:
                continue
            for split in (0, 1):
                after = left - s.batch + split
                done = n - after
                if after < split or done < 0:
                    continue
                low = sum(sorted(lens)[:done]) + split
                high = sum(sorted(lens, reverse=True)[: done + split]) - split
                if low <= processed <= high:
                    edge.append((left, after))
        edges.append(edge)
        states.append({v for _, v in edge})
    target = {0}
    bounds = []
    for e in reversed(edges):
        target = {u for u, v in e if v in target}
        assert target
        bounds.append((min(target), max(target)))
    return tuple(np.minimum(v, g.c.astype(int)) for v in zip(*bounds[::-1]))


def verify_steps(job: str, log: list) -> pd.DataFrame:
    steps = pd.read_csv(BASE / "reach-steps.csv").query("job==@job").copy()
    steps.c = steps.c.astype(str)
    assert len(steps) == 270 and steps.measured.sum() == 48
    for r in steps.itertuples():
        line = log[r.line - 1]
        k = {a: int(b) for a, b in re.findall(r"#([\w-]+): (\d+)", line)}
        assert k["new-token"] == r.tokens and k["new-seq"] == r.batch
        assert min(r.full, r.batch + k["queue-req"]) == r.queue, (job, r.line, k, r)
    cl = clients(job).reset_index().groupby("phase").prompt_tokens.agg(list)
    for pool, g in steps.groupby("pool"):
        assert g.tokens.sum() == sum(cl[pool])
        lo, hi = envelopes(g, cl[pool])
        steps.loc[g.index, "lo"] = lo
        steps.loc[g.index, "hi"] = hi
    return steps[
        ["job", "pool", "line", "tokens", "measured", "batch", "queue", "full", "lo", "hi", "c"]
    ]


def verify_archive(job: str) -> list:
    root = ROOT / job
    config = load(root / "prefill-settings.json")
    assert config["served_model_name"] == "Qwen4-35B-A3B"
    assert config["enable_eplb"] and config["ep_num_redundant_experts"] == 24
    assert config["tp_size"] == config["ep_size"] == 8
    assert config["dtype"] == "bfloat16" and config["deepep_mode"] == "normal"
    arm = "q4f6" + job[3]
    roles = load(root / (arm + "-archived.json"))["roles"]
    out = []
    for kind in ("data", "prefill"):
        for name, entry in roles[arm + "-" + kind]["files"].items():
            path = data(job, kind) / name
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            assert digest == entry["sha256"], path
            out.append(dict(job=job, kind=kind, name=name, sha256=digest))
    return out


def extract() -> None:
    save(pd.DataFrame(row for j in ARMS for row in verify_archive(j)), "archive")
    totals = []
    schedule = []
    layer_data = {}
    for j in ARMS:
        raw, log = get_job(j)
        if j not in [U, B, V]:
            ss = load(ROOT / j / "sm60-active.json")
            assert ss["ranks"] == list(range(8)) and all(
                v["num_sms"] == 60 for v in ss["config"].values()
            )
        if j in [U, T, B, S]:
            schedule.append(verify_steps(j, log))
        for r, t, rows, recv in raw:
            totals.append(r)
            key = f"{j}_{r['step']}"
            layer_data[key] = t
            layer_data[key + "r"] = rows.astype("int32")
            layer_data[key + "v"] = recv
    df = pd.DataFrame(totals)
    for x, y in ORDERS:
        assert df[df.job.isin([x, y])].layout.nunique() == 1
    np.savez_compressed(OUT / "raw.npz", **layer_data)
    save(df, "sample")
    save(pd.concat(schedule), "schedule")
    compare(df)


if __name__ == "__main__":
    extract()
