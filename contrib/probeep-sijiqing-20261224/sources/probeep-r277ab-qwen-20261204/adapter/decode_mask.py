"""Private PE-05 trial: zero invalid rows in the fresh BF16 decode output."""

import hashlib
import inspect
import json
from functools import wraps
from pathlib import Path
from textwrap import dedent

_LAYER_SHA = "3d8d62a7ab822756ba3d59825ac6b37881bc7f0f6f88418ed903634b329eeb87"
_ORIGINAL_RETURN = "return output.masked_fill(~valid_mask, 0)"


def _replace_return(original):
    """Change just the final mask on the method's fresh down-projection result."""
    body = dedent(inspect.getsource(original))
    if body.count(_ORIGINAL_RETURN) != 1:
        raise RuntimeError("unexpected BF16 low-latency output mask")
    source = body.replace(_ORIGINAL_RETURN, "return output.masked_fill_(~valid_mask, 0)")
    # The pinned method uses a type imported only during static analysis.
    # Keep the original module's deferred annotations when compiling it separately.
    namespace = {}
    exec(compile("from __future__ import annotations\n" + source,
                 "<live29 private BF16 decode mask>", "exec", dont_inherit=True),
         original.__globals__, namespace)
    return namespace[original.__name__]


def install(layer):
    """Replace only the pinned inference method in this worker process."""
    import torch
    import torch.distributed as dist

    original = layer.forward_unquantized_deepep_ll
    path = Path(inspect.getsourcefile(original))
    if hashlib.sha256(path.read_bytes()).hexdigest() != _LAYER_SHA:
        raise RuntimeError("unqualified SGLang BF16 low-latency implementation")
    masked_in_place = _replace_return(original)
    logged = set()

    @wraps(original)
    def forward(instance, dispatch_output):
        if torch.is_grad_enabled() or dispatch_output.hidden_states.dtype != torch.bfloat16:
            return original(instance, dispatch_output)
        output = masked_in_place(instance, dispatch_output)
        local_rows = dispatch_output.topk_ids.shape[0]
        batch_kind = "batch" if local_rows > 1 else "single"
        if batch_kind not in logged:
            logged.add(batch_kind)
            print("LIVE29_LL_INPLACE_MASK " + json.dumps(dict(
                rank=dist.get_rank(), kind=batch_kind, local_decode_rows=local_rows,
                shape=list(output.shape), output_bytes=output.numel() * output.element_size(),
                original_source_sha256=_LAYER_SHA,
            )), flush=True)
        return output

    layer.forward_unquantized_deepep_ll = forward
