"""Optional Qwen diagnosis from the actual predictor, router, and FFN path."""

from contextlib import ExitStack, contextmanager
from time import monotonic_ns


class BatchEvidence:
    def __init__(self, runtime, rank):
        self.runtime, self.rank = runtime, rank
        self.proposal = self.topk = self.counts = None
        self.timeline = []
        self.ready_at_route = None

    def mark(self, name):
        self.timeline.append({"stage": name, "host_ns": monotonic_ns()})

    @contextmanager
    def hooks(self, source, target):
        rt = self.runtime
        original = rt.submit_prediction
        if "submit_prediction" in vars(rt):
            raise RuntimeError("prediction submission already traced")

        def submit(proposal, *, weight_version=0):
            if self.proposal is not None:
                raise RuntimeError("two predictor proposals for the same layer and batch")
            self.proposal = proposal
            self.mark("prediction_proposal_at_source_prepare_attention")
            return original(proposal, weight_version=weight_version)

        with ExitStack() as hooks:
            for layer, attr, phase in (
                (source, "self_attn", "source_attention_host_enter"),
                (source, "mlp", "source_moe_host_enter"),
                (target, "self_attn", "target_attention_host_enter"),
            ):
                mod = getattr(layer, attr)
                hooks.callback(mod.register_forward_pre_hook(
                    lambda *_args, tag=phase: self.mark(tag)
                ).remove)
            rt.submit_prediction = submit
            hooks.callback(delattr, rt, "submit_prediction")
            yield

    def true_route(self, ids, valid_rows):
        if self.topk is not None:
            raise RuntimeError("two actual router observations for the same batch")
        self.mark("target_logical_top8_first_host_observation")
        self.topk = ids[:valid_rows].detach().clone()
        state = self.runtime.predictor_replica
        ticket = state.ticket if state is not None else None
        # This is a nonblocking local event query. The target rank's receipt
        # is authoritative; a host observation cannot backdate device readiness.
        self.ready_at_route = (ticket[2].query() if ticket is not None and
                               ticket[0].dst == self.rank else None)

    def placement(self, counts, residents, ticket, ready, choice):
        self.mark("target_competition_host_decision")
        self.counts = counts
        current_candidates = []
        for dst, bank in enumerate(residents):
            for slot, expert in enumerate(bank, start=self.runtime.home):
                if expert < 0 or not counts[dst][expert]:
                    continue
                speculative = ticket is not None and (
                    dst, slot, expert) == (ticket.dst, ticket.slot, ticket.expert)
                current_candidates.append({
                    "expert": expert, "dst": dst, "slot": slot,
                    "true_dest_routes": counts[dst][expert],
                    "available_from": "current_prediction" if speculative else "resident",
                })
        if choice.candidate_count != len(current_candidates):
            raise RuntimeError("recorded candidate count differs from CRAFT")
        self.competition = {
            "candidates": current_candidates, "true_cold_admitted_to_scoring": 0,
            "prefetch_ready_at_scoring": ready,
            "home_ns": choice.home_ns, "winner_ns": choice.end_ns,
            "reason": choice.status,
        }

    def finalize(self, rows, predict):
        if self.topk is None or self.counts is None or predict != (self.proposal is not None):
            raise RuntimeError("incomplete live Qwen observation")
        self.mark("model_forward_host_return")
        # Copy evidence after the forward. Neither the move decision nor timing
        # for the paired workload depends on these diagnostic reads.
        actual = self.topk.detach().cpu().tolist()
        guess = self.proposal.local_topk.detach().cpu().tolist() if predict else None
        evidence = {
            "timeline": self.timeline, "ready_at_route_on_destination": self.ready_at_route,
            "competition": self.competition,
            "logical_rows": [[key[0], key[1], true, guess[i] if predict else None]
                             for i, (key, true) in enumerate(zip(rows.token_keys, actual, strict=True))],
            "predicted_candidates": [],
        }
        if predict:
            placements = self.proposal.placement
            proposed = placements["replica_expert"].detach().cpu().tolist()
            planned = placements["slot_count"].detach().cpu().tolist()
            for dst, bank in enumerate(proposed):
                for i, expert in enumerate(bank, start=self.runtime.home):
                    if expert >= 0 and planned[dst][i] > 0 and expert // self.runtime.home != dst:
                        evidence["predicted_candidates"].append({
                            "expert": expert, "dst": dst, "proposed_slot": i,
                            "predicted_routes": planned[dst][i],
                            "true_dest_routes": self.counts[dst][expert],
                            "true_global_routes": sum(row[expert] for row in self.counts),
                        })
        return evidence
