"""Recalculate timing budgets; no synthetic service measurements."""

from __future__ import annotations

import numpy as np
import pandas as pd

from verify import (
    BASE,
    OUT,
    PREV,
    SLICES,
    A,
    B,
    R,
    S,
    T,
    U,
    clients,
    data,
    group,
    load,
    save,
)


def traffic(raw: dict, fr: pd.DataFrame) -> dict:
    small = []
    for row in load(PREV / "goal-theory-dec23/traffic_oracle.json")["rows"]:
        m = row["modes"]
        for mode, v in m.items():
            e = np.array(v["edges_including_local"])
            np.fill_diagonal(e, 0)
            p = max(e.sum(0).max(), e.sum(1).max())
            assert (
                p == max(v["send_remote_peak"], v["recv_remote_peak"])
                and e.sum() == v["remote_rows"]
            )
            small.append(
                dict(
                    mode=mode,
                    remote=e.sum(),
                    peak=p,
                    lower=(m["oracle"]["remote_rows"] + 7) // 8,
                    tokens=row["tokens"],
                    work=v["peak128"],
                    ffn=v["ffn_peak"],
                )
            )
    g = pd.DataFrame(small).groupby("mode").sum()
    assert len(small) == 18 * len(g)
    save(g.reset_index(), "routing18")
    archive = [load(data(R) / f"resident-rank{i}.json") for i in range(8)]
    for i, a in enumerate(archive):
        assert a["rank"] == i and a["predictor"] == a["auction"] == a["copy"] == 0
        assert len(a["samples"]) == 12 and a["policy"] == "resident-token"
    rows = []
    for s in fr[(fr.job == R) & (fr["sample"] == 1)].itertuples():
        key = f"{R}_{s.step}"
        q = [
            next(z for z in a["samples"] if z["arm"] == s.pool and z["step"] == s.step)
            for a in archive
        ]
        for layer in range(40):
            x = [z["layers"][layer] for z in q]
            assert all(
                z["logical_ok"] and z["gate_ok"] and z["applied_ok"] and z["layer"] == layer
                for z in x
            )
            assert sum(z["valid"] for z in x) == s.tokens
            assert np.array_equal(
                np.sum([z["hist"] for z in x], axis=0), raw[key + "r"][:, layer].ravel()
            )
            out = dict(pool=s.pool, layer=layer, moved=sum(z["moved"] for z in x))
            for k in ["before", "after"]:
                e = np.array([z[k + "_edges"] for z in x])
                if k == "after":
                    assert np.array_equal(e.sum(0), raw[key + "v"][:, layer])
                np.fill_diagonal(e, 0)
                out[k] = e.sum()
                out["p" + k] = max(e.sum(0).max(), e.sum(1).max())
                if k == "before":
                    prior = e
                else:
                    # With one reassignment per token, the audited greedy policy
                    # eliminates a destination iff such an action exists.
                    assert (e <= prior).all()
                    np.testing.assert_array_equal((prior - e).sum(1), [z["moved"] for z in x])
                    out["min_send"] = e.sum(1).max()
                    out["tight"] = out["min_send"] == out["pafter"]
            rows.append(out)
    e = pd.DataFrame(rows)
    assert len(e) == 480
    save(e, "edges")
    a = e.groupby("pool").sum()
    a["cut"] = 1 - a.pafter / a.pbefore
    paired = fr[fr.job == A].merge(
        fr[fr.job == R], on=["pool", "sample"], suffixes=("_off", "_on"), validate="1:1"
    )
    paired["same"] = paired.tokens_off == paired.tokens_on
    paired = paired.join(a.cut, on="pool")
    for name in ["D", "C", "F", "M"]:
        paired[name + "_save"] = paired[name + "_off"] - paired[name + "_on"]
        paired[name + "_err"] = paired[name + "_off"] * paired.cut - paired[name + "_save"]
    save(paired, "paired")
    return a.cut.to_dict()


def work(rows: np.ndarray, layout: np.ndarray, tile: int) -> tuple:
    """Peak lower bounds: eligible active slots only vs arbitrary destination relaxation."""
    idx = layout.ravel()
    w = (np.bincount(idx, weights=rows.ravel(), minlength=256).astype(int) + tile - 1) // tile
    masks = np.zeros(256, int)
    np.bitwise_or.at(masks, idx, (rows.ravel() > 0) * np.repeat(1 << np.arange(8), 35))
    v = np.bincount(masks, weights=w, minlength=256).astype(int)
    assert v[0] == 0
    for b in range(8):
        part = v.reshape(-1, 2, 1 << b)
        part[:, 1, :] += part[:, 0, :]
    return (
        max((n + i.bit_count() - 1) // i.bit_count() for i, n in enumerate(v) if i),
        (w.sum() + 7) // 8,
    )


def frames(raw: dict, fr: pd.DataFrame, cut: dict) -> tuple:
    detail = []
    layers = []
    arr = []
    for j in [U, T, B, S]:
        layouts = np.load(data(j) / "layout.npz")["physical_to_logical_map"].astype(int)
        for s in fr[fr.job == j].itertuples():
            key = f"{j}_{s.step}"
            t = raw[key]
            r = raw[key + "r"]
            db, d, f, cb, c, m = t.sum(1).T
            i = m.argmax()
            dc = d + c

            def drop(x: np.ndarray) -> float:
                return m.max() - (m - x).max()

            scale = cut[s.pool] if j in [U, T] else 4 / 7
            rec = dict(job=j, pool=s.pool, step=s.step, line=s.line, c=s.c, tokens=s.tokens)
            detail.append(
                dict(
                    **rec,
                    M=m[i],
                    D=d[i],
                    C=c[i],
                    F=f[i],
                    bar=(db + cb)[i],
                    gap=m[i] - (db + d + f + cb + c)[i],
                    noD=drop(d),
                    noC=drop(c),
                    noF=drop(f),
                    noU=drop(dc),
                    halfU=drop(dc / 2),
                    noAll=drop(dc + f),
                    altD=drop(d * scale),
                    altC=drop(c * scale),
                    altU=drop(dc * scale),
                    alt2=drop(dc * 6 / 7) if j in [B, S] else np.nan,
                    slow=i,
                    new=(m - dc).argmax(),
                )
            )
            arr.append(np.array([m, d, c, f]))
            if j == U and s.step == 7:
                save(
                    pd.DataFrame(
                        dict(
                            rank=range(8),
                            M=m,
                            D=d,
                            F=f,
                            C=c,
                            afterC=m - c,
                            afterD=m - d,
                            afterDC=m - dc,
                        )
                    ),
                    "combine7",
                )
            for z in range(40):
                w = r[:, z, :]
                tile = s.tile
                if j in [S, B]:
                    assert set(layouts[z][w.ravel() > 0]) == set(range(8))
                    assert (w.sum(1) == s.tokens).all() and ((w > 0).sum(1) == 1).all()
                    assert ((layouts[z].reshape(8, 35) < 8).sum(1) == 1).all()
                blocks = ((w + tile - 1) // tile).sum(1)
                active, free = work(w, layouts[z], tile)
                assert free <= active <= blocks.max()
                y = t[:, z, 2]
                x0, y0 = blocks - blocks.mean(), y - y.mean()
                layers.append(
                    dict(
                        **rec,
                        layer=z,
                        peak=blocks.max(),
                        active=active,
                        free=free,
                        agree=blocks[y.argmax()] == blocks.max(),
                        xx=x0 @ x0,
                        xy=x0 @ y0,
                        yy=y0 @ y0,
                        spread=y.max() - y.mean(),
                    )
                )
    a = pd.DataFrame(layers)
    for j, g in a[a.job.isin([U, T])].groupby("job"):
        xy = g[["xx", "xy"]]
        beta = xy.sum() - xy.groupby(g.pool).transform("sum")
        b = beta.xy / beta.xx
        a.loc[g.index, "slope"] = b
        a.loc[g.index, "err"] = g.yy - 2 * b * g.xy + b * b * g.xx
        a.loc[g.index, "active_ms"] = b * (g.peak - g.active)
        a.loc[g.index, "free_ms"] = b * (g.peak - g.free)
    save(a, "layer_work")
    df = pd.DataFrame(detail).join(
        a.groupby(["job", "line"])[["active_ms", "free_ms", "spread"]].sum(min_count=1),
        on=["job", "line"],
    )
    save(df, "frames")
    return df, np.array(arr)


def target(weights: np.ndarray, arr: np.ndarray, need: float, mode: str, dc: float = 1.0) -> float:
    """Uniform time fractions needed at a fixed endpoint, not action feasibility."""
    m, d, c, f = arr.transpose(1, 0, 2)

    def margin(x: float) -> float:
        amount = (d + c) * x if mode == "dc" else dc * (d + c) + f * x
        return weights @ (m.max(1) - (m - amount).max(1)) - need

    if margin(1) < 0:
        return np.nan
    if margin(0) >= 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(45):
        mid = (lo + hi) / 2
        if margin(mid) < 0:
            lo = mid
        else:
            hi = mid
    return hi


def project(df: pd.DataFrame, arr: np.ndarray) -> None:
    jobs = pd.read_csv(OUT / "schedule.csv", dtype={"c": str})
    old = pd.read_csv(BASE / "assessment/projection.csv", dtype={"c": str})
    cols = df.columns.drop(["job", "pool", "step", "line", "c", "tokens", "slow", "new"])
    result = []
    error = []
    frontier = []
    for j in [U, T, B, S]:
        fr = df[df.job == j]
        vals = fr[cols]
        rest = vals.groupby(fr.pool).transform("sum") - vals
        pred = rest.mul(
            fr.tokens / (fr.groupby("pool").tokens.transform("sum") - fr.tokens), axis=0
        )
        for k in ["M", "noC", "noD", "noU"]:
            error.append(
                dict(
                    job=j,
                    metric=k,
                    mae=(pred[k] - vals[k]).abs().mean(),
                    wape=(pred[k] - vals[k]).abs().sum() / vals[k].sum(),
                )
            )
        for c in SLICES:
            sample = group(fr, c)
            st = group(jobs[jobs.job == j], c)
            ref = group(clients(j), c).ttft_ms
            base = group(clients(U if j in [U, T] else B), c).ttft_ms.mean()
            mask = st.line.to_numpy()[:, None] == sample.line.to_numpy()
            eq = st.pool.to_numpy()[:, None] == sample.pool.to_numpy()
            n = sample.tokens.to_numpy()
            assert np.array_equal(mask.sum(1), st.measured) and (mask.sum(0) == 1).all()
            assert np.array_equal((mask @ n), st.tokens * st.measured) and (mask <= eq).all()
            scale = mask + eq * (
                (st.tokens.to_numpy() * (1 - st.measured.to_numpy()) / (eq @ n))[:, None]
            )
            for scope in ["batch", "queue", "full", "lo", "hi"]:
                w = st[scope].to_numpy() / len(ref)
                weights = w @ scale
                row = dict(
                    job=j,
                    c=c,
                    scenario=scope,
                    n=len(ref),
                    ttft=ref.mean(),
                    k=w.sum(),
                    threshold=base * 0.1,
                )
                row.update(dict(zip(cols, weights @ sample[cols].to_numpy())))
                if scope in ["batch", "queue", "full"]:
                    z = old[(old.job == j) & (old.c == c) & (old.scenario == scope)].iloc[0]
                    for k in ["M", "noC", "noD", "noU", "halfU"]:
                        np.testing.assert_allclose(row[k], z[k], atol=1e-5)
                for key, need in [("orig", base * 0.1), ("own", ref.mean() * 0.1)]:
                    for mode in ["dc", "f"]:
                        row[mode + "_" + key] = target(weights, arr[sample.index], need, mode)
                row.update(break_even=row["altU"] / w.sum(), remain=base * 0.1 - row["noU"])
                if scope in ["batch", "queue", "full"]:
                    m, d, comb, f = arr[sample.index].transpose(1, 0, 2)
                    for dc in [0.0, 0.25, 0.5, 0.75, 1.0]:
                        for k in [0.0, 1.0]:
                            need = base * 0.1 + k * w.sum()
                            req = target(weights, arr[sample.index], need, "f", dc)
                            after = m - dc * (d + comb) - req * f
                            gross = weights @ (m.max(1) - after.max(1))
                            net = gross - k * w.sum()
                            frontier.append(
                                dict(
                                    job=j,
                                    c=c,
                                    scenario=scope,
                                    dc=dc,
                                    cost=k,
                                    required_f=req,
                                    mean_D=d[np.arange(len(m)), m.argmax(1)].mean() * (1 - dc),
                                    mean_C=comb[np.arange(len(m)), m.argmax(1)].mean() * (1 - dc),
                                    mean_F=f[np.arange(len(m)), m.argmax(1)].mean() * (1 - req),
                                    new_M=after.max(1).mean() + k,
                                    net=net,
                                    ttft=ref.mean() - net,
                                )
                            )
                result.append(row)
    save(pd.DataFrame(result), "budget")
    save(pd.DataFrame(frontier), "frontier")
    save(pd.DataFrame(error), "fill_error")


if __name__ == "__main__":
    with np.load(OUT / "raw.npz") as raw:
        fr = pd.read_csv(OUT / "sample.csv", dtype={"c": str})
        df, arr = frames(raw, fr, traffic(raw, fr))
        project(df, arr)
