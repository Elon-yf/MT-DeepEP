"""Optional, no-move Qwen probe for the first divergent model stage."""

import base64
from hashlib import sha256
import json
import zlib


def tensor_bytes(tensor):
    return tensor.detach().cpu().contiguous().numpy().tobytes()


class GateStages:
    def __init__(self, rows, index):
        self.rows, self.index = rows, index
        self.values = {}
        self.ids0, self.weights0, self.weight1 = None, None, None

    def take(self, name, value):
        import torch
        if (name in self.values or value.ndim != 2 or value.dtype != torch.bfloat16
                or len(value) not in (self.rows.total_input_rows // 2, self.rows.total_input_rows)):
            raise RuntimeError(f"unexpected {name} stage tensor: {value.shape} {value.dtype}")
        i = self.rows.indices[0] if len(value) == self.rows.total_input_rows else 0
        self.values[name] = value[i].detach().clone()

    def gate(self, layer, module, args, result):
        if len(args) != 1 or not isinstance(result, tuple) or len(result) != 2 or result[1] is not None:
            raise RuntimeError("unexpected Qwen ReplicatedLinear contract")
        self.take(f"gate_input_{layer}", args[0])
        self.take(f"logits_{layer}", result[0])
        if layer == 1:
            self.weight1 = module.weight.detach()

    def topk0(self, _module, _args, result):
        if self.ids0 is not None or result.topk_ids.shape != (self.rows.total_input_rows // 2, 8):
            raise RuntimeError("unexpected source-layer logical Top-8")
        self.ids0 = result.topk_ids[0].detach().clone()
        self.weights0 = result.topk_weights[0].detach().clone()

    def gates(self, scope, source, target):
        for layer, block in enumerate((source, target)):
            def capture(module, args, result, layer=layer):
                self.gate(layer, module, args, result)

            scope.callback(block.mlp.gate.register_forward_hook(capture).remove)
        scope.callback(source.mlp.topk.register_forward_hook(self.topk0).remove)

    def finish(self, out, actual, expert=None):
        import torch
        required = {"gate_input_0", "logits_0", "entry_1", "gate_input_1", "logits_1"}
        if self.values.keys() != required or self.weight1 is None or self.ids0 is None:
            raise RuntimeError("missing first-two-layer stage probe")
        tensors = {k: base64.b64encode(tensor_bytes(v.view(torch.int16))).decode("ascii")
                   for k, v in self.values.items()}
        record = dict(index=self.index, rank=self.rows.rank, position=self.rows.token_keys[0][1],
                      gate_weight_1_sha256=sha256(tensor_bytes(self.weight1.view(torch.int16))).hexdigest(),
                      logical_0=self.ids0.tolist(), top8_weights_0=self.weights0.tolist(),
                      logical_1=actual[0].tolist(), bf16=tensors)
        if expert is not None:
            record["expert_0"] = expert.finish()
        name = f"gate-stages-{self.index:02d}-rank{self.rows.rank}.json.zlib"
        with (out / name).open("xb") as f:
            f.write(zlib.compress(json.dumps(record, separators=(",", ":")).encode("ascii"), 6))
