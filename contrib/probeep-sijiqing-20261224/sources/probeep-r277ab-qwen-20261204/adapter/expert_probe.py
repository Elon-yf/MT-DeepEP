"""Optional L0 expert-chain oracle for the matched-request accuracy replay."""

import base64
from contextlib import ExitStack, contextmanager
from functools import wraps


@contextmanager
def replace(obj, name, wrapper):
    original = getattr(obj, name)
    own = name in vars(obj)
    patched = wrapper(original)
    setattr(obj, name, patched)
    try:
        yield
    finally:
        if own:
            setattr(obj, name, original)
        else:
            delattr(obj, name)


def relative(actual, reference):
    actual, reference = actual.float(), reference.float()
    return ((actual - reference).norm() / reference.norm().clamp_min(1e-12)).item()


def encode(tensor):
    import torch
    return base64.b64encode(tensor.contiguous().view(torch.int16).numpy()).decode("ascii")


def decode(value):
    import torch
    return torch.frombuffer(bytearray(base64.b64decode(value, validate=True)), dtype=torch.bfloat16)


class ExpertStages:
    """Follow one real source row per rank through L0 only, leaving outputs intact."""

    def __init__(self, stages, dist, group):
        self.stages, self.dist, self.group = stages, dist, group
        self.result = None
        self.residual = None
        self.output = None

    def gather(self, record):
        world = [None, None]
        self.dist.all_gather_object(world, record, group=self.group)
        return world

    def residual_hook(self, native):
        @wraps(native)
        def run(*args, **kwargs):
            result = native(*args, **kwargs)
            self.stages.take("residual_0", result[1])
            self.residual = self.stages.values.pop("residual_0").cpu()
            return result
        return run

    def hook(self, native, runtime):
        @wraps(native)
        def forward(x, ids, gates, **kwargs):
            rank = self.stages.rows.rank
            if self.result is not None or (runtime.rank, runtime.world, runtime.home) != (rank, 2, 64):
                raise RuntimeError("unqualified L0 expert probe")
            captures = {}

            def dispatch_hook(fn):
                @wraps(fn)
                def dispatch(*args, **kw):
                    if "dispatch" in captures:
                        raise RuntimeError("L0 issued a second dispatch")
                    captures["dispatch"] = fn(*args, **kw)
                    return captures["dispatch"]
                return dispatch

            def combine_hook(fn):
                @wraps(fn)
                def combine(rows, handle, *args, **kw):
                    if ("reduce" in captures or "dispatch" not in captures
                            or captures["dispatch"][4] is not handle):
                        raise RuntimeError("L0 combine lost its matching receive handle")
                    captures["reduce"] = rows
                    return fn(rows, handle, *args, **kw)
                return combine

            transfers_before = runtime.transfers
            with ExitStack() as scope:
                scope.enter_context(replace(runtime.buffer, "dispatch", dispatch_hook))
                scope.enter_context(replace(runtime.buffer, "combine", combine_hook))
                output, copied = native(x, ids, gates, **kwargs)
            self.output = output[0].detach().cpu()
            self.result = self.compare(runtime, x[0].detach().cpu(), ids[0].tolist(),
                                       gates[0].tolist(), captures, transfers_before)
            return output, copied
        return forward

    def compare(self, runtime, x, logical, scales, captures, transfers_before):
        import torch
        import torch.nn.functional as F

        received, received_ids, received_scales, _, handle, _ = captures["dispatch"]
        reduced = captures["reduce"]
        rank, slots, ffn = runtime.rank, runtime.dispatch_slots, runtime.ffn
        if (len(logical) != 8 or len(set(logical)) != 8 or
                any(not 0 <= e < 128 for e in logical) or self.residual is None
                or not torch.equal(x, self.stages.values["gate_input_0"].cpu())
                or logical != self.stages.ids0.tolist()):
            raise RuntimeError("L0 expert rows differ from Gate")
        peers = self.gather(dict(x=encode(x), logical=logical, scales=scales,
                                 routed=runtime.routed[0].tolist(), slots=slots))
        prefix = [0, *handle[0][:, rank].tolist()]
        senders = handle[3].tolist()
        sources, positions = ffn.sources.tolist(), ffn.positions.tolist()
        local_slots = ffn.m_indices.index_select(0, ffn.positions).tolist()
        cache = {}

        def reference(src, weights, slot):
            key = src, tuple(w[slot].data_ptr() for w in weights)
            if key not in cache:
                vec = decode(peers[src]["x"]).float()
                gate, up, down = (w[slot].detach().cpu().float() for w in weights)
                g = F.linear(vec, gate).bfloat16()
                u = F.linear(vec, up).bfloat16()
                act = F.silu(g) * u
                cache[key] = F.linear(act.float(), down).bfloat16()
            return cache[key]

        def sum_rows(rows):
            return sum(rows, torch.zeros_like(x, dtype=torch.float32)).bfloat16()

        evidence = []
        for src, peer in enumerate(peers):
            if peer["slots"] != slots:
                raise RuntimeError("L0 dispatch slot counts differ across ranks")
            expected_ids = [p % slots if p // slots == rank else -1 for p in peer["routed"]]
            rows = [i for i in range(prefix[src], prefix[src + 1]) if senders[i] == 0]
            ref_home = sum_rows(reference(src, runtime.home_weights, e % runtime.home).float() * s
                                for e, s in zip(peer["logical"], peer["scales"], strict=True)
                                if e // runtime.home == rank)
            rec = dict(expected_slots=expected_ids, receive_rows=rows, home=encode(ref_home))
            zero = encode(torch.zeros_like(x))
            if len(rows) != 1:
                rec.update(receive_matches=False, reduced=zero, computed=zero)
                if not rows and all(i < 0 for i in expected_ids):
                    rec["receive_matches"] = True
            else:
                row = rows[0]
                local_ids = received_ids[row].tolist()
                local_scales = received_scales[row].tolist()
                row_x = received[row].detach().cpu()
                rec["receive_matches"] = (local_ids == expected_ids
                    and torch.equal(row_x, decode(peer["x"]))
                    and all(local_scales[i] == s for i, s in enumerate(peer["scales"])
                            if expected_ids[i] >= 0))
                rec["receive_input_error"] = relative(row_x, decode(peer["x"]))
                rec["received_slots"] = local_ids
                rec["expected_logical"] = [peer["logical"][i] for i, p in enumerate(expected_ids) if p >= 0]
                rec["routes"] = []
                native_sum, computed = [], []
                for i, (source, position, slot) in enumerate(zip(sources, positions, local_slots, strict=True)):
                    if source != row:
                        continue
                    actual = ffn.down[position].detach().cpu()
                    packed = ffn.input[position].detach().cpu()
                    scale = ffn.scales[i].item()
                    ref = reference(src, ffn.weights, slot)
                    rec["routes"].append(dict(slot=slot, input_exact=torch.equal(packed, row_x),
                                              gemm_error=relative(actual, ref)))
                    native_sum.append(actual.float() * scale)
                    computed.append(ref.float() * scale)
                actual_reduced = reduced[row].detach().cpu()
                rec["reduce_error"] = relative(actual_reduced, sum_rows(native_sum))
                rec["reduced"], rec["computed"] = encode(actual_reduced), encode(sum_rows(computed))
            evidence.append(rec)
        outputs = self.gather(evidence)
        selected = [rows[rank] for rows in outputs]
        combine = sum_rows(decode(row["reduced"]).float() for row in selected)
        physical = sum_rows(decode(row["computed"]).float() for row in selected)
        home = sum_rows(decode(row["home"]).float() for row in selected)
        for row in selected:
            for key in ("reduced", "computed", "home"):
                del row[key]
        return dict(slots=slots, physical_ids=peers[rank]["routed"],
                    source_transfers=runtime.transfers - transfers_before, peers=selected,
                    combine_error=relative(self.output, combine),
                    physical_ffn_error=relative(self.output, physical),
                    home_ffn_error=relative(self.output, home),
                    physical_vs_home_error=relative(physical, home),
                    bf16=dict(actual_ffn_0=encode(self.output), home_ffn_0=encode(home),
                              residual_0=encode(self.residual)))

    def finish(self):
        entry = self.stages.values["entry_1"].cpu()
        bf16 = self.result["bf16"]
        rebuild = (self.output.float() + self.residual.float()).bfloat16()
        oracle = (decode(bf16["home_ffn_0"]).float() + self.residual.float()).bfloat16()
        self.result["actual_add_error"] = relative(entry, rebuild)
        self.result["oracle_add_error"] = relative(entry, oracle)
        bf16["oracle_entry_1"] = encode(oracle)
        return self.result
