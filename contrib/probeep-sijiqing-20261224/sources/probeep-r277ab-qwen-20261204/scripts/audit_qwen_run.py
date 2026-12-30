"""Summarize both EP ranks without counting a copy or a decision twice."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


TAGS = ("R277AB_QWEN_BATCH ", "R277AB_QWEN_DECISION ")
RECORD = re.compile("|".join(map(re.escape, TAGS)))
CHECKPOINTS = Path(__file__).resolve().parents[1] / "probeep_runtime/learned-checkpoints.json"


def decisions(log):
    # Two ranks can append to the same line between a write and its newline.
    decoder = json.JSONDecoder()
    for line in log:
        stop = 0
        while (match := RECORD.search(line, stop)) is not None:
            row, stop = decoder.raw_decode(line, match.end())
            yield row


def routers(ids):
    bank = set(ids)
    if len(ids) != 8 or len(bank) != 8 or any(type(i) is not int or not 0 <= i < 128 for i in bank):
        raise ValueError("invalid logical Top-8 record")
    return bank


def audit(path):
    service = json.loads((path / "service-result.json").read_text())
    if (path / "terminal.rc").read_text().strip() != "0" or not service["success"]:
        raise RuntimeError("service did not complete")
    predict = service["arm"] == "prediction-on"
    detailed = service["diagnostic"]
    targets = tuple(service.get("target_layers", (1,)))
    if targets not in ((1,), tuple(range(1, 48))):
        raise ValueError("unexpected adjacent predictor layer coverage")
    checksums = json.loads(CHECKPOINTS.read_bytes())["files"] if predict else {}
    by_batch = defaultdict(dict)
    group_targets = defaultdict(set)
    with (path / "server.log").open() as log:
        for row in decisions(log):
            layer, rank = row.get("target_layer", 1), row["rank"]
            key = row["batch"], layer
            if (layer not in targets or row.get("source_layer", 0) != layer - 1
                    or rank not in (0, 1) or rank in by_batch[key]
                    or ("logical_rows" in row) != detailed):
                raise ValueError("unexpected layer, rank, or mixed diagnostic arms")
            group_targets[key[0]].add(layer)
            by_batch[key][rank] = row
    if not by_batch or any(ls != set(targets) for ls in group_targets.values()):
        raise RuntimeError("missing qualified live placement on one or more layers")
    winners, transfers, timeline = Counter(), [], []
    by_layer = {i: Counter() for i in targets}
    layer_winners = {i: Counter() for i in targets}
    total = slots = hits = replica_rows = considered = ready_active = active_transfers = 0
    candidates_total = candidates_active = 0
    for (key, layer), pairs in by_batch.items():
        counts = by_layer[layer]
        a, b = (pairs[r] for r in (0, 1))
        for field in ("decision", "expert", "slot", "destination", "planned_rows",
                      "candidates", "hit", "tx", "policy", "checkpoint"):
            if a[field] != b[field]:
                raise RuntimeError(f"both ranks disagreed on {field} in {key}")
        if (a["checkpoint"] != checksums.get(f"layer-{layer:02d}/checkpoint.pt")
                or a["real_demand_copies"] or b["real_demand_copies"]):
            raise RuntimeError("unexpected prediction state or real demand copy in CRAFT")
        ticket = a["tx"]
        winner = ("home" if a["expert"] is None else
                  "current_prediction" if a["hit"] else "resident")
        winners[winner] += 1
        layer_winners[layer][winner] += 1
        counts["batches"] += 1
        considered += a["candidates"]
        counts["replica_candidates_scored"] += a["candidates"]
        observed = a["observed_rows"] + b["observed_rows"]
        if observed != a["planned_rows"]:
            raise RuntimeError("real FFN did not consume the chosen number of rows")
        replica_rows += observed
        counts["replica_ffn_rows"] += observed
        total += a["input_rows"] + b["input_rows"]
        counts["valid_tokens"] += a["input_rows"] + b["input_rows"]
        if (not predict and (ticket or a["hit"])) or (a["hit"] and not (ticket and observed > 0)):
            raise RuntimeError("new predictive consumer did not match a submitted copy")
        submitted_bytes = a["bytes"] + b["bytes"]
        if submitted_bytes != (9 * 1024 * 1024 if ticket else 0):
            raise RuntimeError("copy bytes do not match one global BF16 expert")
        if ticket:
            if ticket["layer"] != layer or ticket["batch"] != key:
                raise RuntimeError("wrong layer or root batch in prefetch ticket")
            counts["prefetched_submitted"] += 1
            counts["prefetched_consumed"] += a["hit"]
            dst = pairs[ticket["dst"]]
            ready_at_scoring = dst.get("prefetch_ready_at_scoring")
            if "prefetch_ready_at_scoring" not in dst:
                ready_at_scoring = dst.get("competition", {}).get("prefetch_ready_at_scoring")
            transfers.append(dict(ticket, bytes=submitted_bytes,
                ready_at_true_route=dst.get("ready_at_route_on_destination"),
                ready_at_scoring=ready_at_scoring,
                used_by_ffn=a["hit"], ffn_rows=observed if a["hit"] else 0))
        if detailed:
            aset, bset = a["predicted_candidates"], b["predicted_candidates"]
            if aset != bset or a["competition"] != b["competition"]:
                raise RuntimeError("candidate or competition witness differs across ranks")
            unique = {(x["expert"], x["dst"]) for x in aset}
            if len(unique) != len(aset):
                raise RuntimeError("duplicate predicted destination candidate")
            candidates_total += len(aset)
            activated_candidates = sum(x["true_dest_routes"] > 0 for x in aset)
            candidates_active += activated_candidates
            counts["candidates_proposed"] += len(aset)
            counts["candidates_activated"] += activated_candidates
            if ticket:
                activated, = [x["true_dest_routes"] > 0 for x in aset
                              if (x["expert"], x["dst"]) == (ticket["expert"], ticket["dst"])]
                active_transfers += activated
                ready_active += activated and transfers[-1]["ready_at_true_route"] is True
                transfers[-1]["true_dest_activated"] = activated
            keys = set()
            for row in (a, b):
                if len(row["logical_rows"]) != row["input_rows"]:
                    raise RuntimeError("missing true source rows")
                for rid, position, real, predicted in row["logical_rows"]:
                    k = (rid, position)
                    if k in keys:
                        raise RuntimeError("duplicated actual token across source ranks")
                    keys.add(k)
                    reference = routers(real)
                    if predict:
                        correct = len(reference & routers(predicted))
                        hits += correct
                        slots += len(reference)
                        counts["matched_slots"] += correct
                        counts["scored_slots"] += len(reference)
                    elif predicted is not None:
                        raise RuntimeError("prediction present on the control arm")
                times = {event["stage"]: event["host_ns"] for event in row["timeline"]}
                true = times["target_logical_top8_first_host_observation"]
                attention = times["source_attention_host_enter"]
                proposal = times.get("prediction_proposal_at_source_prepare_attention")
                if predict and not (proposal <= attention < true):
                    raise RuntimeError("predictor and real model stages are out of order")
                timeline.append({"batch": key, "target_layer": layer, "rank": row["rank"], "stages": times,
                    "prediction_proposal_to_true_route_host_ms":
                        (true-proposal)/1e6 if proposal is not None else None})
    tokens = service["workload"]["input_tokens"]
    if any(v["valid_tokens"] != tokens for v in by_layer.values()):
        raise RuntimeError("each target must see the valid input rows from every successful request")
    return {
        "workload": service["workload"], "prediction": predict, "detailed": detailed,
        "prefill_batches": len(group_targets), "valid_tokens": tokens,
        "layer_decisions": len(by_batch), "target_layers": targets,
        "by_target_layer": {i: dict(c, winner_counts=dict(layer_winners[i]))
                            for i, c in by_layer.items()},
        "target_logical_routes": 8 * total, "winner_counts": dict(winners),
        "replica_candidates_scored": considered, "real_cold_offers_scored": 0,
        "top8": {"matched_slots": hits, "slots": slots,
                 "fraction": hits/slots} if slots else None,
        "predicted_activation": {"active": candidates_active, "proposed": candidates_total,
            "fraction": candidates_active/candidates_total if candidates_total else None}
            if detailed and predict else None,
        "ready_at_true_route": {"ready": ready_active, "submitted_and_activated": active_transfers}
            if detailed and predict else None,
        "prediction_transfers": transfers, "prefetched_submitted": len(transfers),
        "prefetched_consumed": sum(t["used_by_ffn"] for t in transfers),
        "replica_ffn_rows": replica_rows, "timeline_host": timeline if detailed else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    raw = json.dumps(audit(args.job), indent=2) + "\n"
    if args.out:
        with args.out.open("x") as f:
            f.write(raw)
    else:
        print(raw, end="")
