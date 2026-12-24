"""Compare sampled SGLang model stages with the archived Qwen teacher."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib

import torch


def difference(x, y):
    if x.shape != y.shape:
        raise ValueError(f"cannot compare shapes {x.shape} and {y.shape}")
    error = x.float() - y.float()
    return {
        "identical_elements": int(torch.count_nonzero(x == y)),
        "elements": x.numel(),
        "max_abs": float(error.abs().max()),
        "relative_l2": float(error.norm() / y.float().norm().clamp_min(1e-12)),
    }


def top8(row):
    return set(row.float().softmax(-1).topk(8).indices.tolist())


def read_tensor(encoded, n):
    raw = bytearray(base64.b64decode(encoded, validate=True))
    if len(raw) != 2 * n:
        raise ValueError("unexpected BF16 row width")
    return torch.frombuffer(raw, dtype=torch.bfloat16)


def load_shard(root, record):
    p = root / record["path"]
    if sha256(p.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"changed source capture {p}")
    return torch.load(p, weights_only=True, map_location="cpu")


def analyze(manifest, prepared, job, report):
    torch.set_num_threads(2)
    manifest_obj = json.loads(manifest.read_bytes())
    input_obj = json.loads(prepared.read_bytes())
    if input_obj["capture_manifest_sha256"] != sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("teacher capture differs from the matched-request replay")
    if not input_obj["gate_stages"]:
        raise ValueError("the provenance replay did not request layer stages")
    reference_index = {(x["request_id"], x["source_layer"]): x
                       for x in manifest_obj["shards"] if x["source_layer"] in (0, 1)}
    gate_file = manifest.with_name("gate-specs.pt")
    if sha256(gate_file.read_bytes()).hexdigest() != manifest_obj["gate_specs_sha256"]:
        raise ValueError("changed teacher gate specs")
    weight = torch.load(gate_file, weights_only=True, map_location="cpu")[1]["weight"]
    weight_sha = sha256(weight.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()
    result = []
    requests = input_obj["requests"]
    for i in input_obj.get("stage_indices", range(len(requests))):
        req = requests[i]
        idx, reqid, ids = req["index"], req["id"], req["input_ids"]
        ref0, ref1 = (load_shard(manifest.parent, reference_index[reqid, layer])
                      for layer in (0, 1))
        if ref0["token_ids"] != ids or ref1["token_ids"] != ids:
            raise ValueError("different reference token sequences")
        for rank, position in enumerate((0, (len(ids) + 1) // 2)):
            f = job / f"gate-stages-{idx:02d}-rank{rank}.json.zlib"
            observed = json.loads(zlib.decompress(f.read_bytes()))
            if (observed["index"], observed["rank"], observed["position"]) != (idx, rank, position):
                raise ValueError("stage tensor rows do not belong to this request")
            t = observed["bf16"]
            stages = {
                "L0_gate_input": difference(read_tensor(t["gate_input_0"], 2048), ref0["gate_input"][position]),
                "L1_block_entry": difference(read_tensor(t["entry_1"], 2048), ref1["hidden"][position]),
                "L1_gate_input": difference(read_tensor(t["gate_input_1"], 2048), ref1["gate_input"][position]),
                "L1_logits": difference(read_tensor(t["logits_1"], 128), ref0["scores"][position]),
            }
            live_in = read_tensor(t["gate_input_1"], 2048)
            live_logits = read_tensor(t["logits_1"], 128)
            reference_logits = ref0["scores"][position]
            computed = torch.nn.functional.linear(live_in.float(), weight.float()).bfloat16()
            actual = set(observed["logical_1"])
            reference = set(ref0["expert_ids"][position].tolist())
            result.append(dict(
                index=idx, original_index=req.get("original_index", idx), position=position,
                token_id=ids[position], rank=rank, deltas_vs_archived_teacher=stages,
                exact_teacher_gate_weight=observed["gate_weight_1_sha256"] == weight_sha,
                online_vs_teacher_top8=len(actual & reference),
                online_vs_own_logged_logits_top8=len(actual & top8(live_logits)),
                teacher_vs_own_logged_logits_top8=len(reference & top8(reference_logits)),
                cpu_on_live_hidden_vs_online_logits=difference(computed, live_logits),
                cpu_on_live_hidden_vs_online_top8=len(actual & top8(computed)),
            ))
    with report.open("x") as dst:
        json.dump(dict(sampled_rows=result), dst, indent=2)
        dst.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "prepared", "job", "report"):
        cli.add_argument(name, type=Path)
    analyze(**vars(cli.parse_args()))
