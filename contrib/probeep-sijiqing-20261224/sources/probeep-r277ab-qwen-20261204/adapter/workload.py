"""Send a fixed 4096-input/1024-output burst to this job's SGLang loopback port."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import median, quantiles
from threading import Barrier
from time import perf_counter

INPUT, OUTPUT, CONCURRENCY, SEED = 4096, 1024, 32, 20261201
HISTORICAL_REQUESTS_SHA = "23fb0cdd90e378736f3881bad821ad106ed7cebc7d51870f54c48d7cfbe2294f"


def save(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")


def payload(index):
    rng = Random(SEED + index)
    return {
        "input_ids": [rng.randrange(32, 8192) for _ in range(INPUT)],
        "sampling_params": {
            "temperature": 0,
            "ignore_eos": True,
            "max_new_tokens": OUTPUT,
        },
        "stream": True,
    }


def request(index, port, out, gate, timeout, prompt, input_tokens, output_tokens):
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    row = {"request": index, "status": None, "sse_events": 0, "done": False}
    if gate is not None:
        gate.wait(timeout=30)
    row["start"] = perf_counter()
    try:
        conn.request("POST", "/generate", json.dumps(prompt),
                     {"Content-Type": "application/json", "Accept": "text/event-stream"})
        with conn.getresponse() as response, (out / f"sse-{index:02d}.log").open("xb") as raw:
            row["status"] = response.status
            if response.status != 200:
                data = response.read()
                raw.write(data)
                row["http_error"] = data.decode("utf-8", "replace")
            else:
                for line in response:
                    arrived = perf_counter()
                    raw.write(line)
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        row["done"] = True
                        break
                    row["final_event"] = value = json.loads(data)
                    row["sse_events"] += 1
                    meta = value.get("meta_info") or {}
                    if meta.get("completion_tokens", 0) > 0 and "first_token" not in row:
                        row["first_token"] = arrived
    except (OSError, ValueError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        row["end"] = perf_counter()
        conn.close()
    meta = row.get("final_event", {}).get("meta_info") or {}
    row["input_tokens"] = meta.get("prompt_tokens")
    row["output_tokens"] = meta.get("completion_tokens")
    row["finish_reason"] = meta.get("finish_reason")
    row["passed"] = (
        row["status"] == 200
        and row["done"]
        and row["input_tokens"] == input_tokens
        and row["output_tokens"] == output_tokens
        and "error" not in row
        and "first_token" in row
    )
    if row["passed"]:
        row["ttft_ms"] = (row["first_token"] - row["start"]) * 1000
        row["end_to_end_ms"] = (row["end"] - row["start"]) * 1000
        if output_tokens > 1:
            row["tpot_ms"] = (row["end"] - row["first_token"]) * 1000 / (output_tokens - 1)
    save(out / f"response-{index:02d}.json", row)
    return row


def replay_captured(port, out, timeout, capture, expected):
    """Time the exact same, one-token Qwen requests used by the accuracy replay."""
    data = capture.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("paired workload differs from the approved capture")
    info = json.loads(data)
    samples = info["requests"]
    if (info["layer"] != [0, 1] or info["topk"] != 8 or not samples
            or [s["index"] for s in samples] != list(range(len(samples)))
            or len({s["id"] for s in samples}) != len(samples)
            or any(not 2 <= len(s["input_ids"]) <= 512 or
                   any(type(i) is not int or not 0 <= i < 151936 for i in s["input_ids"])
                   for s in samples)):
        raise ValueError("invalid captured Qwen workloads")
    out.mkdir()
    result, signatures = [], {}
    for row in samples:
        i, ids = row["index"], row["input_ids"]
        payload = {"input_ids": ids, "stream": True,
                   "sampling_params": {"temperature": 0, "ignore_eos": True, "max_new_tokens": 1}}
        path = out / f"request-{i:02d}.json"
        save(path, payload)
        signatures[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        result.append(request(i, port, out, None, timeout, payload, len(ids), 1))
        if not result[-1]["passed"]:
            break
    save(out / "input-contract.json", {"capture_sha256": expected, "client_concurrency": 1,
                                      "request_sha256": signatures})
    ttft = [r["ttft_ms"] for r in result if r["passed"]]
    summary = dict(passed=len(ttft) == len(samples), requests=len(samples),
                   completed_exactly=len(ttft), peak_client_inflight=1,
                   input_tokens=sum(r["input_tokens"] or 0 for r in result),
                   output_tokens=sum(r["output_tokens"] or 0 for r in result),
                   ttft_ms=(dict(p50=median(ttft),
                                 p95=quantiles(ttft, n=20, method="inclusive")[18]) if len(ttft) > 1
                            else {"p50": ttft[0], "p95": ttft[0]} if ttft else None))
    save(out / "result.json", summary)
    return summary


def prepare(out, smoke):
    out.mkdir()
    shape = (1, 256, 4) if smoke else (CONCURRENCY, INPUT, OUTPUT)
    concurrency, input_tokens, output_tokens = shape
    prompts, signatures = [], {}
    for index in range(concurrency):
        p = payload(index)
        p["input_ids"] = p["input_ids"][:input_tokens]
        p["sampling_params"]["max_new_tokens"] = output_tokens
        path = out / f"request-{index:02d}.json"
        save(path, p)
        signatures[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        prompts.append(p)
    proof = hashlib.sha256(json.dumps(signatures, sort_keys=True).encode()).hexdigest()
    if not smoke and proof != HISTORICAL_REQUESTS_SHA:
        raise RuntimeError("C32 inputs do not match the previous Qwen request files")
    save(out / "input-contract.json", {
        "historical_exact": not smoke, "smoke_uses_prefix_of_request_zero": smoke,
        "manifest_sha256": proof, "request_sha256": signatures,
    })
    return shape, prompts


def run(port, out, timeout, *, smoke=False):
    (concurrency, input_tokens, output_tokens), prompts = prepare(out, smoke)
    gate = Barrier(concurrency + 1)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(request, i, port, out, gate, timeout, p, input_tokens, output_tokens)
            for i, p in enumerate(prompts)
        ]
        gate.wait(timeout=30)
        rows = [future.result() for future in futures]
    begin = min(row["start"] for row in rows)
    end = max(row["end"] for row in rows)
    edges = sorted((row[key], delta) for row in rows
                   for key, delta in (("start", 1), ("end", -1)))
    active = peak = 0
    for _, delta in edges:
        active += delta
        peak = max(active, peak)
    passed = [row for row in rows if row["passed"]]

    def latency(key):
        values = [row[key] for row in passed]
        if not values:
            return None
        return {
            "p50": median(values),
            "p95": quantiles(values, n=20, method="inclusive")[18]
            if len(values) > 1 else values[0],
        }

    result = {
        "expected": {"requests": concurrency, "input_per_request": input_tokens,
                     "output_per_request": output_tokens, "seed": SEED},
        "peak_client_inflight": peak,
        "completed_exactly": len(passed),
        "failed_requests": [row["request"] for row in rows if not row["passed"]],
        "input_tokens": sum((row["input_tokens"] or 0) for row in rows),
        "output_tokens": sum((row["output_tokens"] or 0) for row in rows),
        "elapsed_s": end - begin,
        "ttft_ms": latency("ttft_ms"),
        "tpot_ms": latency("tpot_ms"),
        "end_to_end_ms": latency("end_to_end_ms"),
        "passed": len(passed) == concurrency and peak == concurrency,
    }
    if result["passed"]:
        result["output_tokens_per_second"] = result["output_tokens"] / (end - begin)
    save(out / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()
    result = run(args.port, args.out, args.timeout)
    print(json.dumps(result), flush=True)
    raise SystemExit(not result["passed"])
