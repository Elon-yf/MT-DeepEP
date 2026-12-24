"""Read adjacent-layer predictions and Gate outputs without submitting a placement."""

from hashlib import sha256
import json


class ShadowTop8:
    def __init__(self, learned):
        self.learned = learned
        self.hidden = self.predicted = self.actual = None

    def submit(self, residual, rows):
        import torch
        if self.hidden is not None or residual.shape[0] != rows.total_input_rows:
            raise RuntimeError("invalid shadow predictor source rows")
        positions = torch.tensor(rows.indices, dtype=torch.long, device=residual.device)
        self.hidden = residual.detach().index_select(0, positions)
        self.predicted = self.learned.predict_top8(self.hidden)

    def true_route(self, ids, valid_rows):
        if self.actual is not None:
            raise RuntimeError("more than one logical Gate output")
        # Snapshot logical IDs before dispatch. Do not hold the mutable routing view.
        self.actual = ids[:valid_rows].detach().clone()

    def finish(self, rows, input_ids, index):
        import torch
        if self.hidden is None or self.actual is None:
            raise RuntimeError("missing predictor input or logical Gate output")
        hidden = self.hidden.cpu()
        hashes = [sha256(row.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()
                  for row in hidden]
        return {
            "index": index, "rank": rows.rank, "batch": rows.key,
            "source_layer": self.learned.target - 1, "target_layer": self.learned.target,
            "checkpoint": self.learned.checkpoint_sha256, "shadow_only": True,
            "rows": [[key[1], input_ids[key], emb, guess, real]
                     for key, emb, guess, real in zip(
                         rows.token_keys, hashes, self.predicted.cpu().tolist(),
                         self.actual.cpu().tolist(), strict=True)],
        }


def run_frozen_requests(path, expected, out, fetch, set_case):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise RuntimeError("accuracy input file differs from the prepared capture")
    info = json.loads(raw)
    samples = info["requests"]
    gate_stages = info.get("gate_stages", False)
    expert_stages = info.get("expert_stages", False)
    stage_indices = info.get("stage_indices", list(range(len(samples))) if gate_stages else [])
    if (info["layer"] != [0, 1] or info["topk"] != 8 or not samples or
            type(gate_stages) is not bool or bool(stage_indices) != gate_stages or
            not isinstance(stage_indices, list) or len(stage_indices) > 8 or
            any(type(i) is not int or not 0 <= i < len(samples) for i in stage_indices) or
            len(set(stage_indices)) != len(stage_indices) or
            type(expert_stages) is not bool or (expert_stages and not gate_stages) or
            [p["index"] for p in samples] != list(range(len(samples))) or
            len({p["id"] for p in samples}) != len(samples) or
            any(not 2 <= len(p["input_ids"]) <= 512 or
                any(type(i) is not int or not 0 <= i < 151936 for i in p["input_ids"])
                for p in samples)):
        raise ValueError("unexpected frozen accuracy requests")
    out.mkdir()
    total = 0
    for sample in samples:
        index, tokens = sample["index"], sample["input_ids"]
        set_case(index=index, tokens=len(tokens), first_pair_only=gate_stages,
                 gate_stages=index in stage_indices,
                 expert_stages=expert_stages and index in stage_indices)
        request = {"input_ids": tokens, "stream": False,
                   "sampling_params": {"temperature": 0, "ignore_eos": True, "max_new_tokens": 1}}
        (out / f"request-{index:02d}.json").write_text(json.dumps(request) + "\n")
        response = fetch("/generate", request, timeout=120)
        (out / f"response-{index:02d}.json").write_bytes(response)
        meta = json.loads(response).get("meta_info", {})
        if (meta.get("prompt_tokens") != len(tokens) or meta.get("completion_tokens") != 1):
            raise RuntimeError(f"accuracy request {index} did not finish its exact input")
        total += len(tokens)
    return dict(passed=True, completed_exactly=len(samples), input_tokens=total,
                output_tokens=len(samples), target_layers=[1] if gate_stages else list(range(1, 48)))
