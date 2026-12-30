"""Compare the frozen Qwen L0→L1 predictor on our exact captured requests."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
TAG = "R277AB_QWEN_ACCURACY "


def digest(raw):
    return sha256(raw).hexdigest()


def save(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def hits(predicted, true):
    if any(len(set(row)) != 8 or any(type(i) is not int or not 0 <= i < 128 for i in row)
           for row in (predicted, true)):
        raise ValueError("expected eight distinct logical Qwen expert IDs")
    return len(set(predicted) & set(true))


def score(count, tokens):
    return dict(hits=count, tokens=tokens, slots=8 * tokens, accuracy=count / (8 * tokens))


def prepare(manifest, weights, output, smoke=None):
    import torch
    sys.path.insert(0, str(ROOT))
    from probeep_runtime.qwen_learned_bridge import layer_identity, load_real_predictor

    torch.set_num_threads(4)
    capture = json.loads(manifest.read_bytes())
    records = [r for r in capture["shards"]
               if (r["split"], r["source_layer"], r["target_layer"]) == ("eval", 0, 1)]
    if (not capture["complete"] or capture["method"] != "learned" or
            len(records) != capture["forward_completed"] or not records):
        raise ValueError("missing part of the original evaluation capture")
    learned = load_real_predictor(weights, 1, "cpu")
    prompts, references, by_token = [], [], {}
    for index, record in enumerate(records):
        source = manifest.parent / record["path"]
        if digest(source.read_bytes()) != record["sha256"]:
            raise ValueError(f"capture bytes changed: {source}")
        shard = torch.load(source, weights_only=True, map_location="cpu")
        ids = shard["token_ids"]
        hid, labels = shard["hidden"], shard["expert_ids"].tolist()
        n = len(ids)
        if (n != record["tokens"] or len(shard["positions"]) != n or shard["positions"] != list(range(n))
                or shard["request_id"] != record["request_id"] or shard["identity"] != layer_identity(1)
                or hid.shape[0] != n or not 2 <= n <= 512):
            raise ValueError(f"request or layer identity changed: {source}")
        predicted = learned.predict_top8(hid).tolist()
        hidden_digests = [digest(row.contiguous().view(torch.int16).numpy().tobytes()) for row in hid]
        tally = 0
        for token, emb, guess, real in zip(ids, hidden_digests, predicted, labels, strict=True):
            tally += hits(guess, real)
            prior = by_token.setdefault(token, (emb, guess))
            if prior[0] != emb or set(prior[1]) != set(guess):
                raise ValueError("same Token ID did not produce the same archived L0 embedding/prediction")
        prompts.append(dict(index=index, id=record["request_id"], input_ids=ids))
        references.append(dict(index=index, id=record["request_id"], hidden_sha256=hidden_digests,
                               predicted=predicted, truth=labels, score=score(tally, n)))
    if len({p["id"] for p in prompts}) != len(prompts):
        raise ValueError("duplicate evaluation request")
    metadata = dict(layer=[0, 1], topk=8, checkpoint=learned.checkpoint_sha256,
                    capture_manifest_sha256=digest(manifest.read_bytes()),
                    data_origin="exact Token IDs from our archived Qwen evaluation capture",
                    calibration_only="these evaluation prompts were already used for early stopping")
    reference = dict(**metadata, requests=references,
                     offline=score(sum(r["score"]["hits"] for r in references),
                                   sum(r["score"]["tokens"] for r in references)))
    if smoke:
        from audit_qwen_run import decisions
        tokens = json.loads((smoke / "workload/request-00.json").read_bytes())["input_ids"]
        logged = {}
        with (smoke / "server.log").open() as handle:
            for batch in decisions(handle):
                for _, pos, true, guess in batch["logical_rows"]:
                    if pos in logged:
                        raise ValueError("duplicate position in archived short run")
                    logged[pos] = (true, guess)
        if set(logged) != set(range(len(tokens))):
            raise ValueError("archived short run lacks exact position coverage")
        common = [(token, *logged[pos]) for pos, token in enumerate(tokens) if token in by_token]
        reference["historical_synthetic_read_only"] = dict(
            **score(sum(hits(guess, true) for true, guess in logged.values()), len(tokens)),
            exact_predicted_sets_on_overlap=sum(set(guess) == set(by_token[t][1])
                                                  for t, _, guess in common),
            overlap_tokens=len(common), distinct_overlap_ids=len({row[0] for row in common}),
            overlap_true_matches=sum(hits(guess, true) for _, true, guess in common),
        )
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    save(output / "inputs.json", dict(**metadata, requests=prompts))
    save(output / "offline.json", reference)
    print(json.dumps({k: v for k, v in reference.items() if k != "requests"}), flush=True)


def compare(output, job, report):
    inputs = json.loads((output / "inputs.json").read_bytes())
    reference = json.loads((output / "offline.json").read_bytes())
    service = json.loads((job / "service-result.json").read_bytes())
    if (not service["success"] or service["arm"] != "prediction-off" or
            not service["diagnostic"] or service["timing_comparable"] or
            service["accuracy_inputs_sha256"] != digest((output / "inputs.json").read_bytes())):
        raise ValueError("controlled run did not finish on the exact frozen inputs")
    captures = defaultdict(dict)
    decoder = json.JSONDecoder()
    with (job / "server.log").open(errors="replace") as handle:
        for line in handle:
            stop = 0
            while (at := line.find(TAG, stop)) != -1:
                v, stop = decoder.raw_decode(line, at + len(TAG))
                if v["rank"] not in (0, 1) or v["rank"] in captures[v["index"]]:
                    raise ValueError("duplicate or unknown EP rank in accuracy evidence")
                captures[v["index"]][v["rank"]] = v
    n_requests = len(inputs["requests"])
    if captures.keys() != set(range(n_requests)) or service["requests"] != n_requests:
        raise ValueError("incomplete request coverage")
    summaries = []
    for p, ref in zip(inputs["requests"], reference["requests"], strict=True):
        idx = ref["index"]
        sent = json.loads((job / "workload" / f"request-{idx:02d}.json").read_bytes())
        if sent["input_ids"] != p["input_ids"] or (ref["id"], ref["index"]) != (p["id"], p["index"]):
            raise ValueError("reference is not the exact payload sent to SGLang")
        per_rank = captures[idx]
        if per_rank.keys() != {0, 1} or per_rank[0]["batch"] != per_rank[1]["batch"] or any(
                v["checkpoint"] != reference["checkpoint"] or not v["shadow_only"]
                for v in per_rank.values()):
            raise ValueError("wrong checkpoint, batch identity, or data path")
        records = sorted(row for v in per_rank.values() for row in v["rows"])
        if [(r[0], r[1]) for r in records] != list(enumerate(p["input_ids"])):
            raise ValueError("online Token positions are not identical to the frozen capture")
        tallies = dict(online_hits=0, hidden_exact=0, prediction_same_set=0,
                       gate_same_set=0, gate_overlap_slots=0,
                       offline_predictor_online_gate_hits=0, online_predictor_offline_gate_hits=0)
        for (pos, _, emb, pred, true) in records:
            old_pred, old_true = ref["predicted"][pos], ref["truth"][pos]
            tallies["online_hits"] += hits(pred, true)
            tallies["hidden_exact"] += emb == ref["hidden_sha256"][pos]
            tallies["prediction_same_set"] += set(pred) == set(old_pred)
            tallies["gate_same_set"] += set(true) == set(old_true)
            tallies["gate_overlap_slots"] += hits(true, old_true)
            tallies["offline_predictor_online_gate_hits"] += hits(old_pred, true)
            tallies["online_predictor_offline_gate_hits"] += hits(pred, old_true)
        summaries.append(dict(index=idx, id=p["id"], tokens=len(records),
                              reference_hits=ref["score"]["hits"], **tallies))
    totals = {key: sum(record[key] for record in summaries) for key in summaries[0]
              if key not in ("index", "id")}
    result = dict(checkpoint=reference["checkpoint"], requests=n_requests, totals=totals,
                  offline=reference["offline"], online=score(totals["online_hits"], totals["tokens"]),
                  per_request=summaries)
    save(report, result)
    print(json.dumps({k: v for k, v in result.items() if k != "per_request"}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    for name in ("manifest", "weights", "output"):
        prep.add_argument(name, type=Path)
    prep.add_argument("--smoke", type=Path)
    comp = sub.add_parser("compare")
    for name in ("output", "job", "report"):
        comp.add_argument(name, type=Path)
    args = vars(cli.parse_args())
    action = args.pop("action")
    {"prepare": prepare, "compare": compare}[action](**args)
