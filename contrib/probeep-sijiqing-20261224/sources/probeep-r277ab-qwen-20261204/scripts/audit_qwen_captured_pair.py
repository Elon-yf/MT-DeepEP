"""Pair the post-fix captured Qwen timings, and keep diagnostic tracing separate."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median, quantiles

from audit_qwen_run import audit


def compare(capture, control, prediction, trace):
    expected = sha256(capture.read_bytes()).hexdigest()
    inputs = json.loads(capture.read_bytes())["requests"]
    runs = {}
    for label, path, arm, detailed in (
        ("control", control, "prediction-off", False),
        ("prediction", prediction, "prediction-on", False),
        ("trace", trace, "prediction-on", True),
    ):
        metadata = json.loads((path / "service-result.json").read_bytes())
        data = audit(path)
        contract = json.loads((path / "workload/input-contract.json").read_bytes())
        if (metadata["replay_inputs_sha256"] != expected or metadata["arm"] != arm
                or metadata["diagnostic"] != detailed or metadata["timing_comparable"] == detailed
                or contract["capture_sha256"] != expected or contract["client_concurrency"] != 1
                or data["workload"]["completed_exactly"] != len(inputs)
                or tuple(data["target_layers"]) != tuple(range(1, 48))):
            raise ValueError(f"{label} does not implement the paired captured request contract")
        outputs, times = [], []
        for row in inputs:
            i, ids = row["index"], row["input_ids"]
            name = f"request-{i:02d}.json"
            payload = (path / "workload" / name).read_bytes()
            request = json.loads(payload)
            response = json.loads((path / "workload" / f"response-{i:02d}.json").read_bytes())
            if (sha256(payload).hexdigest() != contract["request_sha256"][name]
                    or request["input_ids"] != ids or request["stream"] is not True
                    or request["sampling_params"] != dict(temperature=0, max_new_tokens=1, ignore_eos=True)
                    or not response["passed"] or response["input_tokens"] != len(ids)
                    or len(response["final_event"]["output_ids"]) != 1):
                raise ValueError(f"{label} had a changed request or incomplete answer: {i}")
            outputs.append(response["final_event"]["output_ids"])
            ttft_ms = response.get("ttft_ms")
            if (type(ttft_ms) not in (float, int) or not math.isfinite(ttft_ms)
                    or ttft_ms < 0):
                raise ValueError(f"{label} had an invalid first-token time: {i}")
            times.append(ttft_ms)
        launch = json.loads((path / "server-launch.json").read_bytes())
        pin = [launch[k] for k in (
            "argv", "runtime", "inventory", "adapter_inventory", "planner_sha", "devices"
        )]
        runs[label] = (outputs, pin, data, times)
    a, b, c = (runs[key] for key in ("control", "prediction", "trace"))
    if not a[1] == b[1] == c[1]:
        raise ValueError("model, runtime, adapter, planner or devices differ between arms")
    equal = sum(x == y for x, y in zip(a[0], b[0], strict=True))
    stable = sum(x == y for x, y in zip(b[0], c[0], strict=True))

    def percentiles(times):
        return dict(p50=median(times), p95=quantiles(times, n=20, method="inclusive")[18])

    def timing(run):
        data, times = run[2:]
        measured = percentiles(times)
        if measured != data["workload"]["ttft_ms"]:
            raise ValueError("TTFT summary disagrees with individual responses")
        # The first measured request includes first-use setup in this launch path.
        return {k: data[k] for k in ("winner_counts", "prefetched_submitted", "prefetched_consumed",
                                     "replica_ffn_rows", "by_target_layer")} | {
            "ttft_ms": measured,
            "first_request_ttft_ms": times[0],
            "excluding_first_request_ttft_ms": percentiles(times[1:]),
            "per_request_ttft_ms": times,
        }
    detailed = {k: v for k, v in c[2].items() if k != "workload"}
    return dict(requests=len(inputs), tokens=sum(len(row["input_ids"]) for row in inputs),
                greedy_outputs_equal=equal, diagnostic_greedy_outputs_equal=stable,
                target_layers=list(range(1, 48)),
                timing_equivalence_passed=equal == stable == len(inputs), prediction_off=timing(a),
                prediction_on=timing(b), trace_without_ttft=detailed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "control", "prediction", "trace", "output"):
        cli.add_argument(name, type=Path)
    args = vars(cli.parse_args())
    output = args.pop("output")
    result = compare(**args)
    with output.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "trace_without_ttft"}))
