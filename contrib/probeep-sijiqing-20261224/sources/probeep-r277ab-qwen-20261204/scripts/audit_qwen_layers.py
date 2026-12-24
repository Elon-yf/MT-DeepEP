"""Compare all live Qwen block-entry predictions to the exact archived capture."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from audit_qwen_accuracy import TAG, hits, score


ROOT = Path(__file__).resolve().parents[1]
TARGETS = tuple(range(1, 48))


def records(path):
    decoder = json.JSONDecoder()
    with path.open(errors="replace") as handle:
        for line in handle:
            stop = 0
            while (at := line.find(TAG, stop)) != -1:
                record, stop = decoder.raw_decode(line, at + len(TAG))
                yield record


def compare(inputs_path, manifest_path, weights, job):
    import torch

    sys.path.insert(0, str(ROOT))
    from probeep_runtime.qwen_learned_bridge import layer_identity, load_real_predictor

    torch.set_num_threads(4)
    capture_bytes = inputs_path.read_bytes()
    manifest_bytes = manifest_path.read_bytes()
    inputs, manifest = json.loads(capture_bytes), json.loads(manifest_bytes)
    service = json.loads((job / "service-result.json").read_bytes())
    if (
        (job / "terminal.rc").read_text().strip() != "0" or not service["success"]
        or service["arm"] != "prediction-off" or not service["diagnostic"]
        or service["timing_comparable"]
        or service["accuracy_inputs_sha256"] != sha256(capture_bytes).hexdigest()
        or service["workload"]["target_layers"] != list(TARGETS)
        or inputs["capture_manifest_sha256"] != sha256(manifest_bytes).hexdigest()
        or not manifest["complete"] or manifest["method"] != "learned"
        or manifest["pairs"] != [[x - 1, x] for x in TARGETS]
    ):
        raise ValueError("incomplete all-layer run or changed input identity")

    requests = inputs["requests"]
    n = len(requests)
    by_id = {r["id"]: r for r in requests}
    n_tokens = sum(len(r["input_ids"]) for r in requests)
    if (len(by_id) != n or [r["index"] for r in requests] != list(range(n))
            or n != service["requests"] or n != manifest["forward_completed"]
            or n_tokens != service["workload"]["input_tokens"]
            or n != service["workload"]["output_tokens"]):
        raise ValueError("changed request identities, valid token count, or completion count")
    for req in requests:
        i = req["index"]
        payload = json.loads((job / "workload" / f"request-{i:02d}.json").read_bytes())
        response = json.loads((job / "workload" / f"response-{i:02d}.json").read_bytes())
        if (payload["input_ids"] != req["input_ids"] or payload["stream"] is not False
                or response["meta_info"]["prompt_tokens"] != len(req["input_ids"])
                or response["meta_info"]["completion_tokens"] != 1):
            raise ValueError(f"changed request or response {i}")

    audited = {}
    keys = {}
    for row in records(job / "server.log"):
        i, layer, rank = row["index"], row["target_layer"], row["rank"]
        k = (i, layer, rank)
        if (i not in range(n) or layer not in TARGETS or rank not in (0, 1)
                or row["source_layer"] != layer - 1 or not row["shadow_only"] or k in audited):
            raise ValueError(f"invalid or duplicate layer receipt {k}")
        if keys.setdefault(i, row["batch"]) != row["batch"]:
            raise ValueError("one captured request used multiple root batches")
        ids = requests[i]["input_ids"]
        half = (len(ids) + 1) // 2
        expected = list(enumerate(ids))[rank * half:(rank + 1) * half]
        if [(x[0], x[1]) for x in row["rows"]] != expected:
            raise ValueError(f"missing positions or wrong EP sharding at {k}")
        audited[k] = row
    if len(audited) != n * len(TARGETS) * 2 or len(set(keys.values())) != n:
        raise ValueError("missing rank, layer, or batch")

    shards = defaultdict(dict)
    for shard in manifest["shards"]:
        if shard["split"] == "eval":
            k, target = shard["request_id"], shard["target_layer"]
            if target not in TARGETS or k not in by_id or k in shards[target]:
                raise ValueError("unexpected or duplicate archived layer sample")
            shards[target][k] = shard

    outputs = []
    for target in TARGETS:
        predictor = load_real_predictor(weights, target, "cpu")
        totals = dict(
            live_hits=0, old_hits=0, old_prediction_live_gate=0, live_prediction_old_gate=0,
            predicted_sets_equal=0, true_sets_equal=0, true_overlap=0, hidden_exact=0,
        )
        if shards[target].keys() != by_id.keys():
            raise ValueError(f"archived request coverage differs at L{target}")
        for req in requests:
            meta = shards[target][req["id"]]
            shard_path = manifest_path.parent / meta["path"]
            if sha256(shard_path.read_bytes()).hexdigest() != meta["sha256"]:
                raise ValueError(f"archived sample changed: {shard_path}")
            shard = torch.load(shard_path, weights_only=True, map_location="cpu")
            ids = req["input_ids"]
            if (shard["identity"] != layer_identity(target) or shard["request_id"] != req["id"]
                    or shard["token_ids"] != ids or shard["positions"] != list(range(len(ids)))):
                raise ValueError("archived record differs from the live coordinate system")
            old_predictions = predictor.predict_top8(shard["hidden"]).tolist()
            old_labels = shard["expert_ids"].tolist()
            old_hidden = [sha256(row.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()
                          for row in shard["hidden"]]
            ranks = [audited[req["index"], target, rank] for rank in (0, 1)]
            if any(row["checkpoint"] != predictor.checkpoint_sha256 for row in ranks):
                raise ValueError(f"did not use the original weights for layer {target}")
            actual = [token for row in ranks for token in row["rows"]]
            for live, p, t, hidden in zip(actual, old_predictions, old_labels, old_hidden, strict=True):
                _, _, live_hidden, live_p, live_t = live
                totals["live_hits"] += hits(live_p, live_t)
                totals["old_hits"] += hits(p, t)
                totals["old_prediction_live_gate"] += hits(p, live_t)
                totals["live_prediction_old_gate"] += hits(live_p, t)
                p_match, t_match = hits(p, live_p), hits(t, live_t)
                totals["predicted_sets_equal"] += p_match == 8
                totals["true_sets_equal"] += t_match == 8
                totals["true_overlap"] += t_match
                totals["hidden_exact"] += live_hidden == hidden
        outputs.append(dict(source_layer=target - 1, target_layer=target,
                            checkpoint=predictor.checkpoint_sha256,
                            live=score(totals["live_hits"], n_tokens),
                            archived_cpu=score(totals["old_hits"], n_tokens), **totals))
    overall = {key: sum(layer[key] for layer in outputs) for key in totals}
    total_row_pairs = n_tokens * len(TARGETS)
    return dict(
        coverage_passed=True, requests=n, tokens_per_layer=n_tokens,
        online=score(overall["live_hits"], total_row_pairs),
        archived_cpu=score(overall["old_hits"], total_row_pairs),
        live_prediction_old_gate=score(overall["live_prediction_old_gate"], total_row_pairs),
        old_prediction_live_gate=score(overall["old_prediction_live_gate"], total_row_pairs),
        hidden_exact=overall["hidden_exact"], predicted_sets_equal=overall["predicted_sets_equal"],
        true_sets_equal=overall["true_sets_equal"], true_overlap=overall["true_overlap"],
        layer_pairs=len(TARGETS), layers=outputs, job=str(job), inputs=str(inputs_path),
        reference_manifest=str(manifest_path),
        note="Same calibration requests as early stopping. No speculative copies or timing claim.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "manifest", "weights", "job", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    report = compare(args.inputs, args.manifest, args.weights, args.job)
    with args.out.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "layers"}))
