"""Replay the 36 frozen Qwen captures on CPU; no server or GPU requests.

The P labels and waves are groupings from the signed-off fixed routing plan,
not timestamps, physical EP rank assignments or evidence that a host ran.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from audit_qwen_accuracy import hits, score


REVIEWS = Path("/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204")
ARCHIVE = Path("/home/elongao/Paper/big/reproduction-worktrees/promoe/reproduction/evidence")
CAPTURE = REVIEWS / "accuracy-control-20261207/inputs.json"
INPUT_DIGEST = "70223d38e030859636854166b0b430712bb98fee35c98a8c2c50425f4c26945b"
PAIRS = [[i, i + 1] for i in range(47)]
HOSTS = ("79", "83")


def archived_results(stage):
    name = f"promoe-predictor-learned-{stage}01-qwen"
    return ARCHIVE / f"{name}-full-20261123" / "unpacked" / name / "output/results"


def fixed_routes(routes, inputs):
    path = (REVIEWS / "cross-host-2p1d-preflight-20261208/original-script-readonly-20261208"
            / "qwen-ep2-pd-private/formal-routing/formal_routing.py")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != "49b5bdfb9e93171d0a10e6d9c5f06abcc755fa1575adee8ba3f1670ea82cb542":
        raise ValueError("original fixed-routing function changed")
    namespace = {"__name__": "__main__"}
    exec(compile(raw, str(path), "exec"), namespace)
    plan = namespace["unique_json"](routes.read_bytes())
    targets = plan["targets"]
    services = {h: dict(url=targets[h]["prefill_url"], bootstrap_port=targets[h]["bootstrap_port"])
                for h in HOSTS}
    services["22"] = {"url": targets["79"]["decode_url"]}
    expected = namespace["build"](inputs, services)
    encode = namespace["encode"]
    if encode(expected.plan()) != encode(plan):
        raise ValueError("routing plan differs from the approved Qwen36 mapping or workload")
    return plan


def aggregate(rows):
    return score(sum(r["hits"] for r in rows), sum(r["tokens"] for r in rows))


def replay(args):
    plan = fixed_routes(args.routes, args.inputs)
    source = args.inputs.read_bytes()
    raw_manifest = args.manifest.read_bytes()
    inputs = json.loads(source)
    manifest = json.loads(raw_manifest)
    if (sha256(source).hexdigest() != INPUT_DIGEST
            or sha256(raw_manifest).hexdigest() != inputs["capture_manifest_sha256"]
            or not manifest["complete"] or manifest["method"] != "learned"
            or manifest["pairs"] != PAIRS or manifest["forward_completed"] != 36):
        raise ValueError("wrong archived capture")
    records = {(r["request_id"], r["target_layer"]): r for r in manifest["shards"]}
    requests = inputs["requests"]
    expected_keys = {(r["id"], target) for r in requests for _, target in PAIRS}
    if set(records) != expected_keys or len(records) != len(manifest["shards"]):
        raise ValueError("missing or duplicate eval sample")

    import torch
    from probeep_runtime.qwen_learned_bridge import layer_identity, load_real_predictor

    torch.set_num_threads(4)
    by_layer = []
    detail = []
    assignment = plan["prefill_host_by_source_index"]
    widths = plan["workload"]["wave_widths"]
    wave_by_index = [i for i, width in enumerate(widths) for _ in range(width)]
    for src, target in PAIRS:
        learned = load_real_predictor(args.weights, target, "cpu")
        rows = []
        for req in requests:
            index = req["index"]
            record = records[req["id"], target]
            shard = args.manifest.parent / record["path"]
            raw = shard.read_bytes()
            if sha256(raw).hexdigest() != record["sha256"]:
                raise ValueError(f"changed capture: {shard}")
            obj = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")
            n = len(req["input_ids"])
            if (record["source_layer"] != src or record["split"] != "eval" or record["tokens"] != n
                    or obj["identity"] != layer_identity(target) or obj["request_id"] != req["id"]
                    or obj["token_ids"] != req["input_ids"] or obj["positions"] != list(range(n))
                    or obj["hidden"].shape != (n, 2048) or obj["expert_ids"].shape != (n, 8)):
                raise ValueError(f"wrong identity, token coordinates, residual or Gate geometry: {shard}")
            predicted = learned.predict_top8(obj["hidden"]).tolist()
            actual = obj["expert_ids"].tolist()
            count = sum(hits(p, a) for p, a in zip(predicted, actual, strict=True))
            result = dict(source_index=index, request_id=req["id"], planned_p=assignment[index],
                          wave=wave_by_index[index], source_layer=src, target_layer=target,
                          **score(count, n))
            rows.append(result)
            detail.append(result)
        by_layer.append(dict(source_layer=src, target_layer=target,
                             checkpoint_sha256=learned.checkpoint_sha256, **aggregate(rows),
                             by_prefill={h: aggregate([r for r in rows if r["planned_p"] == h])
                                         for h in HOSTS}))
    by_wave = []
    for wave, width in enumerate(widths):
        for host in HOSTS:
            rows = [r for r in detail if r["planned_p"] == host and r["wave"] == wave]
            indices = sorted({r["source_index"] for r in rows})
            by_wave.append(dict(wave=wave, width=width, planned_p=host, requests=len(indices),
                                source_indices=indices, input_tokens=sum(len(requests[i]["input_ids"])
                                                                        for i in indices),
                                **aggregate(rows)))
    return dict(schema="probeep-qwen36-cpu-frozen-top8/v1", scope="CPU_frozen_capture_only",
                caveat="Archived single-device labels; P and wave are plan labels only. "
                       "No new EP2 forward, device timing, transport, FFN or TTFT. "
                       "The eval prompts were used for early stopping.",
                torch_version=torch.__version__, threads=torch.get_num_threads(),
                inputs=str(args.inputs), inputs_sha256=INPUT_DIGEST, manifest=str(args.manifest),
                manifest_sha256=inputs["capture_manifest_sha256"], weights=str(args.weights),
                routes=str(args.routes), plan_sha256=plan["plan_sha256"],
                requests=len(requests), input_tokens=sum(len(r["input_ids"]) for r in requests),
                pairs=len(PAIRS), shards=len(detail), topk=8, overall=aggregate(detail),
                by_prefill={h: aggregate([r for r in detail if r["planned_p"] == h]) for h in HOSTS},
                by_wave=by_wave, by_layer=by_layer, per_request_layer=detail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--inputs", type=Path, default=CAPTURE)
    parser.add_argument("--manifest", type=Path, default=archived_results("online") / "manifest.json")
    parser.add_argument("--weights", type=Path, default=archived_results("train"))
    args = parser.parse_args()
    if not all(path.is_absolute() for path in vars(args).values()) or args.out.exists():
        parser.error("all paths must be absolute; --out must be new")
    data = replay(args)
    with args.out.open("x") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(dict(out=str(args.out), **{key: data[key] for key in
                     ("scope", "requests", "input_tokens", "pairs", "shards", "overall", "by_prefill")})))


if __name__ == "__main__":
    main()
