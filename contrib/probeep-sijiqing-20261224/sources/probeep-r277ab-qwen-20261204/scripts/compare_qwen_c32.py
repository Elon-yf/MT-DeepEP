"""Compare two locally verified, untraced C32 Qwen arms."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from audit_qwen_run import audit


REQUESTS, INPUT, OUTPUT = 32, 4096, 1024
ORIGINAL = "23fb0cdd90e378736f3881bad821ad106ed7cebc7d51870f54c48d7cfbe2294f"


def load(path):
    return json.loads(path.read_text())


def arm(path, prediction):
    name = "prediction-on" if prediction else "prediction-off"
    service = load(path / "service-result.json")
    if service["arm"] != name or service["diagnostic"] or not service["timing_comparable"]:
        raise ValueError(f"{path}: expected the untraced {name} case")
    workload = path / "workload"
    request_hashes = {p.name: sha256(p.read_bytes()).hexdigest()
                      for p in workload.glob("request-*.json")}
    digest = sha256(json.dumps(request_hashes, sort_keys=True).encode()).hexdigest()
    run = load(workload / "result.json")
    if (digest != ORIGINAL or run != service["workload"] or not run["passed"]
            or run["peak_client_inflight"] != REQUESTS or run["completed_exactly"] != REQUESTS
            or run["input_tokens"] != REQUESTS * INPUT or run["output_tokens"] != REQUESTS * OUTPUT):
        raise ValueError(f"{path}: workload did not match the historical burst")
    launch = load(path / "server-launch.json")
    if (launch.pop("current_arm") != name or launch["trace"]
            or launch["competition_policy"] != "craft" or launch["devices"] != "0,1"):
        raise ValueError(f"{path}: server conditions differ from the paired C32 contract")
    launch["image"] = load(path / "container-argv.json")[-2]
    launch["service_entry"] = load(path / "argv.json")[7]
    launch["model_info"] = load(path / "model-info.json")
    tokens = []
    for i in range(REQUESTS):
        out = load(workload / f"response-{i:02d}.json")
        ids = out["final_event"]["output_ids"]
        if (out["request"] != i or not out["passed"] or out["input_tokens"] != INPUT
                or out["output_tokens"] != OUTPUT or not isinstance(ids, list)
                or len(ids) != OUTPUT or any(type(token) is not int for token in ids)):
            raise ValueError(f"{path}: missing complete output IDs for request {i}")
        tokens.append(ids)
    return launch, audit(path), tokens


def compare(on, off):
    on_launch, active, on_tokens = arm(on, True)
    off_launch, control, off_tokens = arm(off, False)
    if on_launch != off_launch:
        raise ValueError("different model, image, adapter, runtime, planner, or serving config")
    differences = {i: first for i, (a, b) in enumerate(zip(on_tokens, off_tokens, strict=True))
                   if (first := next((j for j, (x, y) in enumerate(zip(a, b, strict=True))
                                      if x != y), None)) is not None}
    active_ttft = active["workload"]["ttft_ms"]
    control_ttft = control["workload"]["ttft_ms"]
    return {"historical_requests_sha256": ORIGINAL, "prediction_on": active,
            "prediction_off": control,
            "ttft_ms_on_minus_off": {k: active_ttft[k] - control_ttft[k] for k in ("p50", "p95")},
            "output_id_sequences_equal": REQUESTS - len(differences),
            "first_output_id_difference_zero_based": differences}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("on", type=Path)
    parser.add_argument("off", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.on, args.off)
    with args.out.open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")
