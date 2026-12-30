"""Follow one action from selection to elapsed time, keeping experimental arms separate."""

from __future__ import annotations

import numpy as np
import pandas as pd

from verify import PREV, ROOT, F, V, W, clients, data, load, records, save


def decisions() -> None:
    out = []
    for j in [F, V, W]:
        steps = pd.DataFrame(records(data(j) / "steps.jsonl"))
        assert steps.loc[steps.step == 123, "anchor_rows"].item() == 14373 * 8
        steps = steps[steps.step != 123]
        assert steps.anchor_rows.sum() == 8 * clients(j).prompt_tokens.sum()
        assert len(steps) == 270 and steps.step.is_unique
        out.append(
            dict(
                job=j,
                plans=steps.plan.count(),
                routed=steps.routed.sum(),
                issued=steps.issued.count(),
                published=steps.published.count(),
                uses=steps.consumed.count(),
                moved=steps.moved.sum(),
            )
        )
    save(pd.DataFrame(out), "switch")
    net = pd.DataFrame(load(PREV / "goal-net-fit/net.json")["pairs"])
    hold = pd.json_normalize(load(PREV / "goal-cost-holdout/holdout.json")["rows"])
    merged = hold.merge(net, on=["step", "batch"], validate="1:1")
    assert len(merged) == 25
    np.testing.assert_allclose(merged["delta.max_layer"], merged.max_moe_delta)
    test = merged[(merged.batch == 33) & merged.resident].copy()
    assert len(test) == 12
    test["false_positive"] = (test.tile128_est < 0) & (test.max_moe_delta >= 0)
    save(test, "misses")


def devices(job: str) -> list:
    return [list(records(data(job) / f"q4clock-rank{i}.jsonl")) for i in range(8)]


def paired() -> None:
    inputs = devices("s22rnv35")
    out = []
    for rec in load(PREV / "goal-prune35/layer-proof-r35.json")["pairs"]["records"]:
        f = rec["frame"]
        for h in range(2):
            runs = {}
            for i in range(h * 4, h * 4 + 4):
                r = [a[f]["pair"]["runs"][i] for a in inputs]
                k = rec["order"][i]
                assert all(a["mode"] == k and len(a["layers"]) == 40 for a in r)
                assert all(not z["issued"] for a in r for z in a["layers"])
                runs[k] = r
                end = max(r, key=lambda a: a["total_ms"])
                ms = np.array([v["ms"] for v in end["layers"]])[:, 1:].sum(0)
                out.append(
                    dict(
                        c=[1, 8, 32][f // 4],
                        frame=f,
                        half=h + 1,
                        mode=k,
                        elapsed=end["total_ms"],
                        pre=ms[0],
                        D=ms[1],
                        F=ms[2],
                        C=ms[3],
                        other=end["total_ms"] - ms[:4].sum(),
                    )
                )
            for x, y in zip(runs["R"], runs["S"], strict=True):
                for a, b in zip(x["layers"], y["layers"], strict=True):
                    assert (
                        all(a[k] == b[k] for k in ["action", "counts", "recv_rows"])
                        and a["native"][:2] == b["native"][:2]
                    )
    d = pd.DataFrame(out)
    assert len(d) == 48
    save(d, "replay35")
    arms = {
        k: g.drop(columns="mode").set_index(["c", "frame", "half"]).sort_index()
        for k, g in d.groupby("mode")
    }
    contrasts = []
    for a, b in ["ER", "RS", "SC", "RC", "EC", "ES"]:
        change = arms[b] - arms[a]
        for c, g in change.groupby(level="c"):
            contrasts.append(
                dict(
                    c=c,
                    contrast=a + b,
                    faster=sum(g.elapsed < 0),
                    low=g.elapsed.min(),
                    high=g.elapsed.max(),
                    first=g.xs(1, level="half").elapsed.mean(),
                    second=g.xs(2, level="half").elapsed.mean(),
                    before=arms[a].loc[c].elapsed.mean(),
                    after=arms[b].loc[c].elapsed.mean(),
                    **g.mean().to_dict(),
                )
            )
    save(pd.DataFrame(contrasts), "contrast35")


def continuous() -> None:
    job = "s22rnv34"
    ranks = devices(job)
    proof = load(ROOT / job / "layer-proof.json")["actions"]["frames"]
    clocks = []
    events = []
    for f, p in enumerate(proof):
        if p["mode"] == "seed":
            continue
        q = [r[f] for r in ranks]
        t = np.array([r["times_ms"] for r in q])
        layer = np.array([r["whole_layer_ms"] for r in q])
        m = np.array([r["moe_inclusive_ms"] for r in q])
        pre = np.array([r["device_edges"]["moe_entry_to_dispatch_enter_ms"] for r in q])
        span = np.array([r["whole_span_ms"] for r in q])
        k = span.argmax()
        dc = t[:, :, 1] + t[:, :, 4]
        clocks.append(
            dict(
                c=1 if f < 18 else 32,
                frame=f,
                mode=p["mode"],
                span=span[k],
                layer=layer.max(0).mean(),
                noDC_layer=(layer - dc).max(0).mean(),
                noDC_span=(span - dc.sum(1)).max(),
                moe=m[k].sum(),
                pre=pre[k].sum(),
                D=t[k, :, 1].sum(),
                F=t[k, :, 2].sum(),
                C=t[k, :, 4].sum(),
                tail=m[k].sum() - pre[k].sum() - t[k][:, [1, 2, 4]].sum(),
            )
        )
        for i, z in enumerate(p["layers"]):
            if not z["issued"]:
                continue
            src, dst = [v // 35 for v in z["quote"][1:3]]
            sender = q[src]["whole_actions"][i]
            assert z["ready"] == sender["late"]
            rows = q[0]["whole_actions"][i]["hist"][280]
            win = z["primary_gain128"]
            old = z["native"][2]
            use = bool(z["ready"] and rows and win >= max(2, old))
            assert use == (z["action"] == "primary")
            assert q[dst]["whole_actions"][i]["slot_flags"] == [int(use)] * 2 + [-1, -1]
            events.append(
                dict(
                    frame=f,
                    mode=p["mode"],
                    layer=i,
                    src=src,
                    dst=dst,
                    ms=sender["ipc_ms"],
                    ready=z["ready"],
                    early=sender["early"],
                    use=use,
                    win=win,
                    resident=old,
                    strict=use and win > old,
                    rows=z["moved"] if use else 0,
                )
            )
    assert len(events) == 262
    save(pd.DataFrame(events), "copy34")
    save(pd.DataFrame(clocks), "span34")
    for m in pd.read_csv(PREV / "goal-race34/matched34.csv").itertuples():
        pair = [
            (
                r[m.before_frame]["whole_actions"][m.layer_id],
                r[m.after_frame]["whole_actions"][m.layer_id],
            )
            for r in ranks
        ]
        assert (
            all(x[k] == y[k] for x, y in pair for k in ["logical", "gates"])
            == m.same_logical_and_gates
        )


if __name__ == "__main__":
    decisions()
    paired()
    continuous()
