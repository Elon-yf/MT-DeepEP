"""The cross-server publish budget has to fit the bank it publishes.

`PROBEEP_CROSS_SERVER_HEADROOM_MB` defaulted to 16 MB.  One FP8 expert bank on
MiMo-V2.5 is 25.17 MB (7168 x 4096 plus scales, measured in the frozen profile),
so the planner's capacity test (`projected <= tx_headroom`) refused every seed
before a single byte moved: the cross-server plane in `musa_experts` was dead by
default on exactly the topology that needs it.  The budget is an admission
number on a 16-element tensor, not an allocation, so deriving it from the bank
costs nothing.
"""
from __future__ import annotations

import ast
import pathlib
import sys
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from probeep_runtime.expert_migration import cross_server_budget  # noqa: E402

BANK = 25_171_968  # bytes per FP8 expert, frozen world16 profile


def _identity_helper_namespace(batch_ref):
    source = pathlib.Path(__file__).with_name("sglang_prefill.py")
    tree = ast.parse(source.read_text())
    helper = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_normal_explicit_batch_identity"
    )
    import torch

    namespace = {
        "torch": torch,
        "_normal_forward_batch_ref": batch_ref,
        "_normal_forward_batch_epoch": 17,
        "current_normal_root_forward": lambda: None,
    }
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["_normal_explicit_batch_identity"]


def test_attention_epoch_is_not_a_synthetic_moe_batch_identity() -> None:
    helper = _identity_helper_namespace(SimpleNamespace())
    import torch

    assert helper(SimpleNamespace(), torch.zeros(1), SimpleNamespace()) is None


def test_explicit_forward_batch_identity_is_preserved() -> None:
    helper = _identity_helper_namespace(SimpleNamespace(batch_id="request-7"))
    import torch

    assert helper(SimpleNamespace(), torch.zeros(1), SimpleNamespace()) == "request-7"


def test_cross_server_launcher_fails_closed_on_official_moe_selection() -> None:
    launcher = pathlib.Path(__file__).parents[3] / "tools" / "sglang_2x1_launch.py"
    source = launcher.read_text()
    assert 'os.environ.get("PROBEEP_CROSS_SERVER_MIGRATION") == "1"' in source
    assert 'os.environ["PROBEEP_NORMAL_REQUIRE_DEEPEP"] = "1"' in source
    assert 'SGLANG_NORMAL_REQUIRE_DEEPEP=1' in source


def test_normal_probeep_installs_shared_root_owner_without_full_certificate() -> None:
    source = pathlib.Path(__file__).with_name("sglang_prefill.py").read_text()
    assert "def install_normal_forward_batch_epoch" in source
    shared_branch = source[source.index(
        'elif variant == "probeep" and fp8_mode:'):source.index(
        '    def forward(layer, hidden_states, topk_output):',
        source.index('elif variant == "probeep" and fp8_mode:'))]
    assert "install_normal_forward_batch_epoch" in shared_branch
    assert "SGLANG_NORMAL_BATCH_EPOCH_REGISTERED" in shared_branch
    assert "PROBEEP_CROSS_SERVER_SYNTHETIC_BATCH_ID" not in source
    assert 'batch_identity = ("cross_epoch", implicit_epoch)' not in source
    hook_start = source.index("def install_normal_forward_batch_epoch")
    hook_end = source.index("def install(variant):", hook_start)
    assert "note_normal_forward_batch(forward_batch)" in source[hook_start:hook_end]


def test_prefill_forward_fails_closed_before_official_fallback() -> None:
    """The runtime gate must reject a non-DeepEP dispatcher before fallback.

    The launcher can set the requirement while SGLang's selection hook is
    bypassed.  This source-level contract keeps that alternate selection path
    from silently serving the official implementation under a ProbeEP label.
    """
    source = pathlib.Path(__file__).with_name("sglang_prefill.py").read_text()
    start = source.index("if not isinstance(impl, _DeepEPDispatcherImplNormal):")
    block = source[start:source.index("batch_identity =", start)]
    gate = block.index(
        'os.environ.get("PROBEEP_NORMAL_REQUIRE_DEEPEP", "0") == "1"'
    )
    reject = block.index("raise AssertionError", gate)
    fallback = block.index("return run_official", reject)
    assert gate < reject < fallback
    assert "type(impl).__module__" in block
    assert "refusing the official fallback" in block


def test_default_budget_carries_more_than_one_bank() -> None:
    budget, weight = cross_server_budget(BANK)
    assert weight == BANK
    assert budget >= BANK, "a budget below one bank carries nothing"
    assert budget == 8 * BANK


def test_default_budget_beats_the_old_constant_that_refused_every_seed() -> None:
    budget, _ = cross_server_budget(BANK)
    assert budget > 16 * 1024 * 1024
    # The old default, for the record: one 25.17 MB bank did not fit.
    assert 16 * 1024 * 1024 < BANK


def test_unknown_bank_falls_back_to_the_frozen_payload_size() -> None:
    for missing in (0, None, -1):
        budget, weight = cross_server_budget(missing)
        assert weight == BANK
        assert budget >= BANK


def test_an_explicit_override_still_wins() -> None:
    budget, weight = cross_server_budget(BANK, 64)
    assert budget == 64 * 1024 * 1024
    assert weight == BANK
    # A zero or negative override is a mistake, not a request for no budget.
    assert cross_server_budget(BANK, 0)[0] == 8 * BANK
    assert cross_server_budget(BANK, -8)[0] == 8 * BANK


# --- the seed planner's verdict -------------------------------------------
from probeep_runtime.expert_migration import (  # noqa: E402
    SEED_STOP_REASONS,
    cross_server_deferred_expert,
    cross_server_stop_reason,
)


def test_stop_reason_index_matches_the_kernel_summary_layout() -> None:
    """`moonep_plan.cu`: `kSeedSummaryStopReason = 2 * kNumServers + 2`."""
    for servers in (1, 2, 4):
        index = 2 * servers + 2
        summary = [0] * (index + 2)
        summary[index] = 3
        assert cross_server_stop_reason(summary, servers) == "endpoint_budget"


def test_stop_reason_names_cover_the_enum() -> None:
    assert SEED_STOP_REASONS[0] == "balanced"
    assert SEED_STOP_REASONS[2] == "no_marginal_gain"
    assert SEED_STOP_REASONS[-1] == "placement_failure"
    summary = [0] * 8
    for value, name in enumerate(SEED_STOP_REASONS):
        summary[6] = value
        assert cross_server_stop_reason(summary, 2) == name


def test_an_out_of_range_or_short_summary_does_not_raise() -> None:
    assert cross_server_stop_reason([], 2) == "unknown(short)"
    summary = [0] * 8
    summary[6] = 99
    assert cross_server_stop_reason(summary, 2) == "unknown(99)"
    assert cross_server_deferred_expert(summary, 2) == 0
    assert cross_server_deferred_expert([], 2) == -1


def test_the_zero_seed_case_is_named_not_silent() -> None:
    """The state that shipped with `requested_cross: 0` must name a reason."""
    summary = [0] * 8
    summary[6] = 1  # kSeedNoCandidate
    summary[7] = 137  # the expert it wanted
    assert cross_server_stop_reason(summary, 2) == "no_candidate"
    assert cross_server_deferred_expert(summary, 2) == 137


# --- one switch selects the data plane ------------------------------------
from probeep_runtime.expert_migration import may_create_ipc_plane  # noqa: E402


def test_cross_server_runs_never_build_the_same_node_ipc_plane() -> None:
    """The gloo `all_gather_object` in `ImmutableWeightIPC.__init__` is created
    from the per-layer path; in cross-server mode the publisher owns the
    transport and a rank with no update closed the pair (-3)."""
    assert may_create_ipc_plane(False) is True
    assert may_create_ipc_plane(True) is False


# --- the publish collective is entered by every rank ----------------------
from probeep_runtime.expert_migration import must_publish_cross_server  # noqa: E402


def test_publish_gate_only_reads_run_level_state() -> None:
    """Rank-local tests broke the collective twice: `transfers` (a rank with an
    empty update skipped it) and the plan-derived flag (only {0..7}, then
    {4..7}, entered).  The gate may only read the run-level switch."""
    assert must_publish_cross_server(True, True) is True
    assert must_publish_cross_server(False, True) is False
    assert must_publish_cross_server(True, False) is False
    assert must_publish_cross_server(False, False) is False


# --- the cross flag comes from the placement, not from the planner owner --
from probeep_runtime.expert_migration import cross_slot_count  # noqa: E402


def test_cross_slot_count_ignores_same_server_replicas() -> None:
    home, rps = 16, 8
    # 16 ranks x 2 replica slots; expert e is owned by rank e // home.
    requested = [[-1, -1] for _ in range(16)]
    requested[0][0] = 0 * home + 0      # expert 0 -> owner rank 0, dest 0 -> same server
    assert cross_slot_count(requested, home, rps) == 0
    requested[9][0] = 0 * home + 3      # expert 3 -> owner rank 0, dest 9 -> other server
    assert cross_slot_count(requested, home, rps) == 1
    requested[9][1] = 8 * home + 5      # expert 133 -> owner rank 8, dest 9 -> same server
    assert cross_slot_count(requested, home, rps) == 1
    requested[2][1] = 9 * home + 1      # expert 145 -> owner rank 9, dest 2 -> other server
    assert cross_slot_count(requested, home, rps) == 2


def test_cross_slot_count_treats_every_rank_alike() -> None:
    """The count must not depend on who is asking: same table, same answer."""
    import random
    random.seed(7)
    table = [[random.choice([-1, random.randrange(256)]) for _ in range(16)]
             for _ in range(16)]
    assert cross_slot_count(table, 16, 8) == cross_slot_count(
        [list(row) for row in table], 16, 8)


# --- the enable flag is a run-level property ------------------------------
from probeep_runtime.expert_migration import cross_server_enabled  # noqa: E402


def test_cross_server_enable_needs_all_three_run_inputs() -> None:
    assert cross_server_enabled("fp8", True, "1") is True
    assert cross_server_enabled("fp8", False, "1") is False   # no planner
    assert cross_server_enabled("bf16", True, "1") is False   # not fp8
    assert cross_server_enabled("fp8", True, "0") is False    # switch off


def test_cross_server_enable_ignores_rank_and_batch_state() -> None:
    """Every rank must answer the same; only immutable inputs are accepted."""
    import inspect

    params = list(inspect.signature(cross_server_enabled).parameters)
    assert params == ["ffn_mode", "has_planner", "migration_env"]


# --- forced, deterministic cross-server cells ----------------------------
from probeep_runtime.expert_migration import forced_cross_server_price  # noqa: E402


def test_forced_price_leaves_a_normal_cell_alone() -> None:
    assert forced_cross_server_price(25_171_968, 1, 0) == (25_171_968, 1)


def test_forced_price_cheapens_the_copy_and_raises_the_cap() -> None:
    """The gate's marginal-gain veto is why the same cell passes or hangs."""
    weight, seeds = forced_cross_server_price(25_171_968, 1, 4)
    assert weight == 25_171_968 // 8
    assert seeds == 4
    # the kernel's own ceiling still applies
    assert forced_cross_server_price(25_171_968, 1, 999)[1] == 32
    assert forced_cross_server_price(7, 1, 1)[0] == 1


# --- the adapter must land on the class the model instantiates ------------
from types import SimpleNamespace  # noqa: E402

from probeep_runtime.expert_migration import (  # noqa: E402
    clamp_candidate_rows, cross_server_collective_mode, fit_replica_slots,
    install_patched_function, memory_fields, publish_expert_set,
    install_patched_method,
    shared_bank,
    module_names_for_patch, modules_needing_patch)


def test_module_names_for_patch_finds_every_copy() -> None:
    names = module_names_for_patch([
        "sglang.srt.layers.moe.ep_moe.layer",
        "other.sglang.srt.layers.moe.ep_moe.layer",
        "sglang.srt.layers.moe.ep_moe.layer_extra",
        "builtins",
    ])
    assert names == ["other.sglang.srt.layers.moe.ep_moe.layer",
                     "sglang.srt.layers.moe.ep_moe.layer"]


def test_install_patched_method_patches_all_owners() -> None:
    def old(self):
        return "official"

    def new(self):
        return "probeep"

    a = SimpleNamespace(DeepEPMoE=type("A", (), {"forward_impl": old}))
    b = SimpleNamespace(DeepEPMoE=type("B", (), {"forward_impl": old}))
    untouched = SimpleNamespace()
    patched = install_patched_method(
        [("m.a", a), ("m.b", b), ("m.c", untouched)], "forward_impl", new)
    assert patched == ["m.a", "m.b"]
    assert a.DeepEPMoE.forward_impl is new and b.DeepEPMoE.forward_impl is new
    assert install_patched_method([("m.c", untouched)], "forward_impl", new) == []


def test_modules_needing_patch_tracks_a_late_copy() -> None:
    """A copy imported after the install must be re-patched, or the launch
    silently serves the official MoE path."""
    def official(self):
        return 1

    def adapter(self):
        return 2

    def mod(impl):
        return SimpleNamespace(DeepEPMoE=type("M", (), {"forward_impl": impl}))

    already, stale = mod(adapter), mod(official)
    names = modules_needing_patch(
        [("m.ok", already), ("m.late", stale)], "forward_impl", adapter)
    assert names == ["m.late"]
    install_patched_method([("m.late", stale)], "forward_impl", adapter)
    assert modules_needing_patch([("m.late", stale)], "forward_impl", adapter) == []


# --- class-level patch vs per-instance binding ---------------------------
def test_forward_wrapper_rebinds_a_per_instance_impl() -> None:
    """The "deep" runner binds `forward_impl` per instance; a class-level patch
    then reports ours=true while every request runs the official code."""
    calls = []

    class Official:
        def forward_impl(self, hidden, topk):
            calls.append("official")
            return "official"

        def forward(self, hidden, topk):
            return self.forward_impl(hidden, topk)

    def adapter(self, hidden, topk):
        calls.append("adapter")
        return "adapter"

    original_forward = Official.forward

    def wrapper(self, hidden, topk):
        if getattr(self, "forward_impl", None) is not adapter:
            self.forward_impl = adapter.__get__(self, type(self))
        return original_forward(self, hidden, topk)

    Official.forward_impl = adapter
    Official.forward = wrapper
    layer = Official()
    layer.forward_impl = lambda hidden, topk: "instance-bound"
    assert layer.forward(None, None) == "adapter"
    assert calls == ["adapter"]


# --- hook the class selection, not the class -----------------------------
def test_install_patched_function_rebinds_importers() -> None:
    """`mimo_v2` imports `get_moe_impl_class` by name; patching only the defining
    module left the model calling the original."""
    def original(*args):
        return "official"

    def replacement(*args):
        return "probeep"

    defining = SimpleNamespace(get_moe_impl_class=original)
    importer = SimpleNamespace(get_moe_impl_class=original)
    unrelated = SimpleNamespace(get_moe_impl_class=lambda *a: "other")
    rebound = install_patched_function(
        [("m.define", defining), ("m.model", importer), ("m.other", unrelated)],
        "get_moe_impl_class", original, replacement)
    assert rebound == ["m.define", "m.model"]
    assert defining.get_moe_impl_class is replacement
    assert importer.get_moe_impl_class is replacement
    assert unrelated.get_moe_impl_class() == "other"


# --- inherited-base dispatch keeps one official callable ------------------
def test_inherited_base_install_keeps_the_official_original_and_guards_recursion() -> None:
    """Base dispatch may be wrapped only after its official body is captured."""
    path = pathlib.Path(__file__).with_name("sglang_prefill.py")
    source = path.read_text()
    install = source[source.index("_adapt_base = os.environ.get"):]
    assert "original = DeepEPMoE.forward_impl" in install
    assert "original = _OfficialFusedMoE.forward_impl" in install
    assert "_patched = install_patched_method(" in install
    # The adapter is wrapped by the opt-in pass profiler *before* both install
    # styles use it, because the served copy is a patched module attribute and a
    # class-only wrapper traced nothing (addendum 163).
    assert "forward = install_pass_profiler(forward)" in source
    assert "if _adapt_base and isinstance(self, DeepEPMoE):" in install
    assert "return forward(self, hidden_states, topk_output)" in install
    assert "return _original(self, hidden_states, topk_output" in install


# --- IPC expert slices must share one source bank ------------------------
def test_exported_slices_are_home_bank_views() -> None:
    """The direct IPC replica cache recovers an owner base as
    `slice_ptr - expert * slice_bytes` and rejects disagreeing handles, so the
    exported slices must be views of one allocation - cloning per expert makes
    the identity impossible, cloning a private bank per layer costs ~1.2 GB per
    layer and OOMs the launch."""
    import torch

    bank = torch.arange(4 * 8, dtype=torch.float32).reshape(4, 8)
    size = bank[0].numel() * bank[0].element_size()
    requested = (1, 3)
    views = {expert: bank[expert] for expert in requested}
    bases = {expert: views[expert].data_ptr() - expert * size for expert in requested}
    assert len(set(bases.values())) == 1
    separate = {expert: bank[expert].clone() for expert in requested}
    assert len({t.data_ptr() - expert * size for expert, t in separate.items()}) == len(requested)


# --- a split hotspot clamps instead of failing the launch ----------------
def test_clamp_candidate_rows_keeps_a_plan_feasible() -> None:
    """`candidate routes exceed remaining owner load` killed a live launch when
    one hotspot was queued for several destinations.  The remainder simply
    stays on its owner, so the plan is clamped rather than rejected."""
    assert clamp_candidate_rows(5, 3) == (3, True)
    assert clamp_candidate_rows(3, 3) == (3, False)
    assert clamp_candidate_rows(5, 0) == (0, True)
    assert clamp_candidate_rows(0, 7) == (0, False)


# --- migration stages report the allocator state they start from ---------
def test_memory_fields_formats_a_snapshot() -> None:
    """The remaining burst OOM has no trace of which allocation needs the last
    ~50 MiB, so each migration stage reports its starting allocator state."""
    fields = memory_fields(2 * 2**20, 3 * 2**20, 2**30)
    assert fields == {"allocated_mb": 2.0, "reserved_mb": 3.0, "free_mb": 1024.0}
    assert memory_fields(None, None, None) == {
        "allocated_mb": None, "reserved_mb": None, "free_mb": None}


# --- the plan itself must be observable --------------------------------
def test_in_node_plan_is_traced() -> None:
    """"No copies" and "no profitable move" look identical from the copy side,
    so the plan reports the replicas it actually used."""
    import pathlib as _pathlib

    source = _pathlib.Path(__file__).with_name("musa_experts.py").read_text()
    assert 'SGLANG_NORMAL_PLAN ' in source
    assert "replicas_used=used" in source
    assert 'PROBEEP_PLAN_TRACE' in source


def test_admission_is_traced_separately_from_the_plan() -> None:
    """A plan can place replicas that admission then rejects; only the admitted
    count decides whether a byte moves."""
    import pathlib as _pathlib

    source = _pathlib.Path(__file__).with_name("musa_experts.py").read_text()
    assert "SGLANG_NORMAL_ADMIT " in source
    assert 'report_trace.get("admitted_count")' in source


def test_zero_cross_admission_keeps_owner_routes_and_group_publish_contract() -> None:
    """Local empty admission does not authorize skipping peers' collective."""
    import pathlib as _pathlib

    source = _pathlib.Path(__file__).with_name("musa_experts.py").read_text()
    block = source[source.index("        if update is None:"):]
    block = block[:block.index("        if (getattr(self, \"normal_no_migration_fast_exit\"")]
    assert "self._normal_cross_server_active = publish_needed" in block
    assert "self._normal_cross_has_choices = False" in block
    assert "self._normal_cross_server_active_slots = 0" in block
    assert "SGLANG_CROSS_SERVER_NO_ADMISSION" in block


def test_agreed_owner_gate_is_independent_of_local_cached_placement() -> None:
    import torch

    source = pathlib.Path(__file__).with_name("musa_experts.py")
    tree = ast.parse(source.read_text())
    owner = next(node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == "MusaExpertRuntime")
    methods = [node for node in owner.body if isinstance(node, ast.FunctionDef)
               and node.name in ("_normal_imbalance_gate", "_normal_route_ids_impl")]
    namespace = {}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"),
         {"os": __import__("os")}, namespace)
    gate = namespace["_normal_imbalance_gate"]
    routes = namespace["_normal_route_ids_impl"]
    decisions = []
    selected = torch.tensor([[0, 15, 16, 129, 255, -1]])
    for placement in (None, {}):
        runtime = SimpleNamespace(
            normal_imbalance_gate=True, planner=object(), ffn_mode="fp8",
            replica_policy="transfer", normal_gate_calls=0,
            normal_gate_batch_reuse_calls=0, normal_placement=placement,
            _active_execution_routes=object() if placement is not None else None,
            normal_gate_bypass_calls=0, normal_gate_hot_calls=0,
            _normal_cross_server_active=placement is not None,
            _normal_cross_has_choices=placement is not None,
            _normal_layout_cache_valid=placement is not None,
            _normal_route_cache_valid=placement is not None,
            _normal_no_migration=True,
            home=16, slots=32, selected=selected,
            normal_route_ns=dict(owner=0, slots=0, cached=0, map=0))
        decisions.append(gate(runtime, batch_decision=True, batch_signature=17))
        assert runtime._normal_cross_server_active is False
        assert runtime._normal_cross_has_choices is False
        assert runtime._normal_layout_cache_valid is False
        assert runtime._normal_route_cache_valid is False
        assert runtime._active_execution_routes is None
        torch.testing.assert_close(routes(runtime), torch.tensor([[0, 15, 32, 257, 495, -1]]))
    assert decisions == [True, True]


def test_cross_publish_drain_has_a_stage_timing_bucket() -> None:
    """Audited cross-plan drain timing must not crash on its first use."""
    import pathlib as _pathlib

    source = _pathlib.Path(__file__).with_name("musa_experts.py").read_text()
    init = source[source.index("self.normal_stage_timings_ms = {"):
                 source.index("        # Whole-forward wall time", source.index(
                     "self.normal_stage_timings_ms = {"))]
    assert '"cross_publish_drain": 0.0' in init
    assert '"cross_publish_drain", drain_started' in source


def test_admission_without_a_data_plane_is_reported() -> None:
    """Committing residency while nothing copies the bytes leaves the route map
    pointing at an unfilled bank; that has to be loud, not silent."""
    import pathlib as _pathlib

    source = _pathlib.Path(__file__).with_name("musa_experts.py").read_text()
    assert "SGLANG_NORMAL_MISSING_PLANE" in source
    assert "_normal_missing_plane_reported" in source


def test_deferred_plane_is_not_reported_as_missing() -> None:
    """A deferred plane is legitimate; only a lost one is a defect, and the lazy
    materialization that pays for IPC export must be traceable."""
    import pathlib as _pathlib

    source = _pathlib.Path(__file__).with_name("musa_experts.py").read_text()
    guard = source.split("SGLANG_NORMAL_MISSING_PLANE")[0]
    assert "not getattr(self, \"defer_weight_ipc\", False)" in guard
    assert "SGLANG_NORMAL_LAZY_PLANE" in source


# --- every rank must join the cross-server publish ---------------------
def test_ranks_without_a_transfer_still_join_the_publish() -> None:
    """The skew-100 hang: only ranks that had a transfer entered the publish
    collectives, so the others returned early and the EP group blocked.  Both
    early returns must join with an empty transfer list."""
    import pathlib as _pathlib

    source = _pathlib.Path(__file__).with_name("musa_experts.py").read_text()
    # Two fast exits plus the deferred async transfer branch.
    assert source.count("self._join_cross_server_publish(update)") == 2
    assert "self._join_cross_server_publish(replace(update, transfers=()))" in source
    helper = source.split("def _join_cross_server_publish")[1].split("return self._broadcast")[0]
    assert "must_publish_cross_server(" in helper
    # the collective itself must accept an empty local transfer list
    assert "transfers = () if update is None else update.transfers" in helper


def test_every_early_return_joins_the_publish() -> None:
    """Four different fast exits skip the transfer path; a rank that takes any
    of them while cross-server publishing is on left the EP group blocked."""
    import pathlib as _pathlib

    source = _pathlib.Path(__file__).with_name("musa_experts.py").read_text()
    joins = source.count("self._join_cross_server_publish(")
    # Four early returns plus the async transfer and post-call sites.
    assert joins == 6, joins
    # the collective must not depend on an update object existing
    assert "def _join_cross_server_publish(self, update=None, *, defer_async=True)" in source


# --- collective mode forbids per-rank early returns --------------------
def test_cross_server_collective_mode_reads_the_switch() -> None:
    assert cross_server_collective_mode("1") is True
    assert cross_server_collective_mode("true") is True
    assert cross_server_collective_mode("0") is False
    assert cross_server_collective_mode("") is False
    # the no-argument form reads PROBEEP_CROSS_SERVER_MIGRATION and returns a bool
    assert isinstance(cross_server_collective_mode(None), bool)


def test_no_rank_returns_early_while_publishing_is_collective() -> None:
    """A rank that returns to the official executor for one layer leaves the
    others blocked in the publish broadcast; the skew-100 deadlock.  All four
    per-rank early returns must be disabled in collective mode."""
    import pathlib as _pathlib

    source = _pathlib.Path(__file__).with_name("sglang_prefill.py").read_text()
    assert source.count("not cross_barrier_required") == 4
    witness = source[source.index('gate_costs["allow_masked_group_home"]'):
                     source.index('official_path_trace.note("gate_masked_group_home"')]
    assert "not cross_barrier_required" in witness
    assert 'and getattr(gate_probe, "masked_group_rejected", False)' in witness
    assert "if _benchmark_toggle.admission_disabled():" in source


def test_prefetch_protocol_check_is_skipped_after_authoritative_gate() -> None:
    """The wrapper gate must not add one all-reduce to every hot layer."""
    import pathlib as _pathlib

    source = _pathlib.Path(__file__).with_name("musa_experts.py").read_text()
    start = source.index(
        'if os.environ.get("PROBEEP_NORMAL_PREFETCH", "0") == "1":'
    )
    block = source[start:source.index("if histogram is not None:", start)]
    assert "_normal_gate_decision_authoritative" in block
    assert "_normal_prefetch_protocol_checked" in block
    assert "self._normal_prefetch_protocol_checked = True" in block


def test_hot_counts_are_rechecked_before_planner() -> None:
    """A hot share bound must not suppress the priced counts gate."""
    import pathlib as _pathlib

    source = _pathlib.Path(__file__).with_name("musa_experts.py").read_text()
    marker = "self._normal_gate_decision_authoritative = ("
    start = source.index(marker)
    block = source[start:start + 900]
    assert "normal_gate_counts is not None" in block
    assert "normal_gate_decision is not False" in block
    assert "normal_gate_counts is None" in block
    assert "normal_gate_batch_signature is not None" in block


def test_root_forward_drains_cross_publish_before_return() -> None:
    import pathlib as _pathlib

    source = _pathlib.Path(__file__).with_name("sglang_prefill.py").read_text()
    run_at = source.index("result = registry.run(")
    drain_at = source.index(
        "drain_normal_cross_publishes(registry.last_runtimes)"
    )
    assert run_at < drain_at


def test_cross_placement_derivation_is_explicitly_opt_in() -> None:
    import pathlib as _pathlib

    source = _pathlib.Path(__file__).with_name("musa_experts.py").read_text()
    start = source.index("def _derive_cross_server_requests")
    block = source[start:source.index("def _normal_cross_admit", start)]
    assert 'PROBEEP_CROSS_SERVER_DERIVE_PLACEMENT", "0"' in block
    assert "owner_server != server" in block
    sync = source[source.index("requested, assigned, _, expert_counts"):
                  source.index("# Every placed row", source.index("requested, assigned, _, expert_counts"))]
    assert "_derive_cross_server_requests(requested, demand)" in sync


def test_cross_server_copy_is_bounded_and_traced() -> None:
    """An illegal memory access inside the publish loop needs the exact slot and
    tensor pair, and an out-of-range slot must be an error, not a wild write."""
    import pathlib as _pathlib

    source = _pathlib.Path(__file__).with_name("musa_experts.py").read_text()
    assert "cross-server replica slot out of range" in source
    assert "SGLANG_CROSS_SERVER_COPY" in source


def test_publish_trace_exposes_endpoint_ownership() -> None:
    """A zero-copy publish must distinguish missing cross endpoints from a
    completed destination reap; the old trace exposed only transfer counts."""
    import pathlib as _pathlib

    source = _pathlib.Path(__file__).with_name("musa_experts.py").read_text()
    start = source.index("def _broadcast_cross_server_weights")
    body = source[start:source.index("\n    def _cross_publish_bookkeeping", start)]
    assert "destinations=transfer_destinations" in body
    assert "owners=transfer_owners" in body
    assert "cross_edges=transfer_cross_edges" in body


# --- the publish union is local, so an empty round is free ----------------
def test_publish_expert_set_is_the_local_union() -> None:
    assert publish_expert_set(()) == []
    assert publish_expert_set(((3, 16, 5), (1, 17, 5), (9, 18, 2))) == [2, 5]


def test_empty_cross_round_enters_no_collective() -> None:
    """The skew-100 deadlock was a skipped round with nothing to send; the union
    must therefore not be negotiated by a collective."""
    import pathlib as _pathlib

    source = _pathlib.Path(__file__).with_name("musa_experts.py").read_text()
    assert "expert_mask" not in source
    assert "experts = publish_expert_set(transfers)" in source


def test_cross_probe_reads_both_nodes_and_both_logs() -> None:
    """A probe that reads one node reported "no error" while the fault was on
    the other one (addendum 113); the tool must cover both."""
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parents[3]
              / "tools" / "cross_probe.py").read_text()
    assert "docker logs --tail 120" in source
    assert "--peer" in source
    assert "FAULT_STACK" in source


def test_reproducer_bounds_only_seed_index_columns() -> None:
    """Seed rows are (expert, dst rank, src rank, bytes...): validating every
    column against the expert count flagged a legitimate 64 MiB byte field."""
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parents[3]
              / "tools" / "repro_plan_cross.py").read_text()
    assert "expert_col, dst_col = seeds[:, 0], seeds[:, 1]" in source
    assert "MUSA_LAUNCH_BLOCKING" in source
    assert "PLANNER_MODULE" in source


def test_cross_publish_is_drained_before_plan_collective() -> None:
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    drain_at = source.index(
        "self._wait_cross_server_publishes_before_collective()"
    )
    histogram_at = source.index("if histogram is not None:", drain_at)
    plan_at = source.index('plan_counts(')
    assert drain_at < plan_at
    assert drain_at < histogram_at


def test_wait_cross_publish_before_collective_waits_for_work(monkeypatch) -> None:
    from types import SimpleNamespace

    from probeep_runtime import musa_experts

    class Work:
        def __init__(self):
            self.completed = True

        def is_completed(self):
            return self.completed

        def wait(self):
            return True

    work = Work()
    synchronized = []
    monkeypatch.setattr(
        musa_experts,
        "torch",
        SimpleNamespace(
            musa=SimpleNamespace(
                synchronize=lambda *args, **kwargs: synchronized.append(True)
            )
        ),
    )
    runtime = object.__new__(musa_experts.MusaExpertRuntime)
    runtime.device = None
    runtime.metadata = None
    runtime._cross_pending_batches = [{
        "works": [work],
        "posting_complete": True,
        "posting_failed": False,
        "completion_event": None,
        "transfers": [],
        "deadline": float("inf"),
    }]
    runtime._cross_server_publish_disabled = False
    runtime._reap_cross_server_publishes = lambda: 7
    assert runtime._wait_cross_server_publishes_before_collective() == 7
    # Work completion with no migration event needs no device-wide fence; the
    # consumer stream ordering is handled when an event is present.
    assert synchronized == []


def test_wait_cross_publish_accepts_work_completed_after_soft_deadline(monkeypatch) -> None:
    from types import SimpleNamespace

    from probeep_runtime import musa_experts

    class Work:
        def wait(self):
            return True

        def is_completed(self):
            return True

    synchronized = []
    monkeypatch.setattr(
        musa_experts,
        "torch",
        SimpleNamespace(
            musa=SimpleNamespace(
                synchronize=lambda *args, **kwargs: synchronized.append(True)
            )
        ),
    )
    runtime = object.__new__(musa_experts.MusaExpertRuntime)
    runtime.device = None
    runtime.metadata = None
    runtime._cross_pending_batches = [{
        "works": [Work()],
        "posting_complete": True,
        "posting_failed": False,
        "completion_event": None,
        "transfers": [],
        "deadline": 0.0,
    }]
    runtime._cross_server_publish_disabled = False
    runtime._reap_cross_server_publishes = lambda: 11
    assert runtime._wait_cross_server_publishes_before_collective() == 11
    assert synchronized == []


def _cross_fence_bystander(monkeypatch):
    import torch
    import weakref

    from probeep_runtime import musa_experts

    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC", "1")
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC_DIAGNOSTIC", "0")
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_WARMUP_TIMEOUT_MS", "8000")
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_PUBLISH_TIMEOUT_MS", "2000")
    runtime = object.__new__(musa_experts.MusaExpertRuntime)
    runtime.rank, runtime.world, runtime.home, runtime.slots = 2, 4, 1, 2
    runtime.device = torch.device("cpu")
    runtime.metadata, runtime.reuse_metadata = object(), object()
    runtime._cross_pending_batches = []
    runtime._cross_collective_fence_pending = True
    runtime._cross_server_publish_disabled = False
    # A bystander's zero-Work event may already have completed while a remote
    # endpoint still needs the first-publish warmup allowance.
    runtime._cross_async_warmup_complete = True
    monkeypatch.setattr(musa_experts.MusaExpertRuntime, "_cross_publish_runtimes", {
        (runtime.rank, runtime.world): weakref.WeakSet([runtime]),
    })

    def forbid_gpu_collective(*args, **kwargs):
        raise AssertionError("publish acknowledgement must use only the CPU group")

    monkeypatch.setattr(musa_experts.dist, "all_gather_into_tensor", forbid_gpu_collective)
    monkeypatch.setattr(musa_experts.dist, "all_reduce", forbid_gpu_collective)
    monkeypatch.setattr(musa_experts.dist, "get_backend", lambda group: (
        "gloo" if group is runtime.reuse_metadata else "mccl"))
    monkeypatch.setattr(musa_experts.dist, "get_process_group_ranks", lambda group: (
        list(range(runtime.world))))
    return runtime, musa_experts


def test_bystander_waits_for_cpu_fence_before_reusing_shared_group(monkeypatch) -> None:
    from datetime import timedelta

    runtime, musa_experts = _cross_fence_bystander(monkeypatch)
    events = []

    def wait(timeout):
        assert isinstance(timeout, timedelta) and timeout.total_seconds() == 10
        assert runtime._cross_collective_fence_pending
        events.append("remote_endpoint_complete")
        return True

    def barrier(*, group, async_op):
        assert group is runtime.reuse_metadata and group is not runtime.metadata
        assert async_op is True
        assert runtime._cross_collective_fence_pending
        events.append("cpu_fence")
        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(musa_experts.dist, "barrier", barrier)
    assert runtime._wait_cross_server_publishes_before_collective() == 0
    assert events == ["cpu_fence", "remote_endpoint_complete"]
    assert not runtime._cross_collective_fence_pending
    assert runtime._wait_cross_server_publishes_before_collective() == 0
    assert events == ["cpu_fence", "remote_endpoint_complete"], "ack was paid twice"


def test_cpu_publish_fence_error_retains_pending_generation(monkeypatch) -> None:
    import pytest

    runtime, musa_experts = _cross_fence_bystander(monkeypatch)
    events = []

    def wait(timeout):
        assert timeout.total_seconds() == 10
        assert runtime._cross_collective_fence_pending
        events.append("failed_wait")
        raise RuntimeError("remote endpoint did not finish")

    def barrier(*, group, async_op):
        assert group is runtime.reuse_metadata and async_op is True
        events.append("cpu_fence")
        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(musa_experts.dist, "barrier", barrier)
    with pytest.raises(RuntimeError, match="remote endpoint did not finish"):
        runtime._wait_cross_server_publishes_before_collective()
    assert events == ["cpu_fence", "failed_wait"]
    assert runtime._cross_collective_fence_pending
    assert runtime._cross_collective_fence_failed
    with pytest.raises(RuntimeError, match="previously failed"):
        runtime._wait_cross_server_publishes_before_collective()
    assert events == ["cpu_fence", "failed_wait"], "failed acknowledgement was resubmitted"
    assert runtime._cross_collective_fence_pending


def test_cpu_publish_fence_never_falls_back_to_default_group(monkeypatch) -> None:
    import pytest

    runtime, musa_experts = _cross_fence_bystander(monkeypatch)
    runtime.reuse_metadata = None

    def barrier(*args, **kwargs):
        raise AssertionError("missing CPU group must fail before a barrier")

    monkeypatch.setattr(musa_experts.dist, "barrier", barrier)
    with pytest.raises((RuntimeError, ValueError), match="Gloo|control|metadata"):
        runtime._wait_cross_server_publishes_before_collective()
    assert runtime._cross_collective_fence_pending


def test_async_publish_keeps_cpu_fence_after_zero_work_early_reap(monkeypatch) -> None:
    import contextlib
    import torch

    runtime, _ = _cross_fence_bystander(monkeypatch)
    runtime.topk = 8
    runtime._cross_collective_fence_pending = False
    runtime.home_fp8_weights = ((torch.zeros((1, 2, 2), dtype=torch.uint8),
                                torch.ones((1, 1, 1))),)
    runtime.replica_fp8_weights = ((torch.empty((1, 2, 2), dtype=torch.uint8),
                                   torch.empty((1, 1, 1))),)
    runtime.fp8_transfer_banks = (runtime.home_fp8_weights, runtime.replica_fp8_weights)
    runtime.pending_requests = []
    runtime.normal_cross_migration_stream = object()
    runtime.stream = SimpleNamespace(wait_event=lambda event: None)
    runtime.normal_cross_server_trace = False
    runtime._cross_publish_weight_version = 0
    runtime._global_cross_transfers = lambda: ((1, 1, 0),)
    event = SimpleNamespace(record=lambda stream: None, query=lambda: True)
    monkeypatch.setattr(torch, "musa", SimpleNamespace(
        stream=lambda stream: contextlib.nullcontext(), Event=lambda: event), raising=False)
    posts = []

    def post(update, *, defer_wait, staging_batches, bank_ticket, migration_batch):
        assert runtime._cross_collective_fence_pending, "global post lacks its CPU fence"
        assert defer_wait and migration_batch
        assert runtime.rank not in {0, 1}, "fixture must be a true bystander"
        assert bank_ticket["works"] == [] and staging_batches == [None]
        posts.append(tuple(update.transfers))
        return 0

    runtime.transfer_weight_batch = post
    assert runtime._publish_cross_server_pairs(((1, 1, 0),)) == 0
    assert posts == [((1, 1, 0),)]
    assert runtime._cross_pending_batches == [], "completed zero-Work state was not reaped"
    assert runtime._cross_collective_fence_pending, "early reap lost remote endpoint ownership"


def test_cross_server_publish_does_not_use_the_weight_stream() -> None:
    """Cross publish allocates staging buffers and writes the replica bank; doing
    that on `normal_weight_stream` while the compute stream owns the bank is a
    cross-stream free (reported as an illegal memory access)."""
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    entry = source.index("async_normal_transfer = (")
    block = source[entry:entry + 500]
    assert "not self.uses_cross_server_now()" in block


def test_intra_node_async_weight_stream_requests_high_priority() -> None:
    """The retained local async-prefetch path gets an auxiliary copy priority."""
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    start = source.index("if self.normal_weight_stream is None:")
    block = source[start:source.index("self.normal_weight_stream.wait_stream", start)]
    assert "torch.musa.Stream(priority=-1)" in block
    assert "except TypeError:" in block
    assert "torch.musa.Stream()" in block


def test_cross_publish_reuses_the_mirrored_weight_batch() -> None:
    """MCCL's batch is collective and mirrored by transfer_weight_batch; every
    hand-rolled variant (single ops, grouped ops, self-addressed dummies) is
    invalid usage on this backend (addendum 121)."""
    import pathlib as _pathlib

    import ast
    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    owner = next(node for node in ast.parse(source).body
                 if isinstance(node, ast.ClassDef) and node.name == "MusaExpertRuntime")
    publish = next(node for node in owner.body if isinstance(node, ast.FunctionDef)
                   and node.name == "_publish_cross_server_pairs")
    block = ast.get_source_segment(source, publish)
    # The call now sits inside a try/finally that bills it to the stage
    # counters, so match the call itself, not its indentation.
    assert "self.transfer_weight_batch(" in block
    assert "_CrossPublishUpdate(transfers=list(todo))" in block
    assert "dist.P2POp(" not in block
    # An empty round must not enter the batch: padding it toward a guessed
    # partner made .79 and .83 disagree (315 copies vs 0, addendum 122).
    assert "if not requests and" not in source
    assert "partner = self.rank ^ 1" not in source
    # cross mode enters even with no real op, so the guard admits both
    assert "if requests or cross_batch:" in source


def test_cross_publish_carrier_constructs_and_supports_bounded_replacement() -> None:
    """The actual carrier must construct under frozen init and split safely."""
    import ast
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    from dataclasses import replace
    from probeep_runtime.musa_experts import _CrossPublishUpdate
    transfers = ((1, 16, 0), (9, 16, 128))
    original = _CrossPublishUpdate(transfers)
    part = replace(original, transfers=transfers[:1])
    assert original.transfers == transfers
    assert part.transfers == transfers[:1]
    static = next(node for node in ast.parse(source).body
                  if isinstance(node, ast.ClassDef) and node.name == "StaticPlan")
    assert static.decorator_list and "dataclass" in ast.unparse(static.decorator_list[0])


def test_padded_batch_gives_every_rank_the_same_arity() -> None:
    """Padding accounts for asymmetric roles, not equal rank-local arity."""
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "expert_migration.py").read_text()
    head = source.index("def padded_batch_edges(")
    namespace = {"__name__": "pad_probe"}
    exec(compile(source[head:], "pad", "exec"), namespace)
    pad = namespace["padded_batch_edges"]

    # Measured shape: the eight owners on the far node post four ops each and
    # one rank on this node receives all of them; three ranks post nothing.
    real_sends = [0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4]
    real_recvs = [32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    edges = pad(real_sends, real_recvs, 32)
    sends, recvs = [0] * 16, [0] * 16
    for source, destination, count in edges:
        assert source != destination
        sends[source] += count
        recvs[destination] += count
    total_sends = [real_sends[i] + sends[i] for i in range(16)]
    total_recvs = [real_recvs[i] + recvs[i] for i in range(16)]
    assert set(total_sends) == {32}, total_sends
    assert total_sends == total_recvs
    assert pad([0] * 4, [0] * 4, 0) == []


def test_bound_cross_arity_matches_gathered_builder_counts() -> None:
    import torch
    import torch.distributed as dist

    from probeep_runtime.expert_migration import mirrored_batch_dummy_edges, padded_batch_edges
    from probeep_runtime.musa_ffn import fp8_weight_transfer_ops

    world, home = 16, 2
    for transfers in (((0, home, 17),),
                      tuple((0, home + i, (8 + i) * home) for i in range(8)),
                      ((0, home, 17), (8, home, 1), (1, home, 17))):
        for bank_count in (2, 3):
            source = tuple((torch.empty((home, 4), dtype=torch.uint8), torch.empty((home, 1)))
                           for _ in range(bank_count))
            target = tuple((torch.empty((8, 4), dtype=torch.uint8), torch.empty((8, 1)))
                           for _ in range(bank_count))
            sends, recvs = [], []
            for rank in range(world):
                requests, _ = fp8_weight_transfer_ops(
                    None, transfers, rank, home, None, home_weights=source,
                    replica_weights=target)
                sends.append(sum(op.op == dist.isend for op in requests))
                recvs.append(sum(op.op == dist.irecv for op in requests))
            assert mirrored_batch_dummy_edges(transfers, world, home, 2 * bank_count) == (
                padded_batch_edges(sends, recvs, max(sends + recvs)))


def test_cross_gate_without_benchmark_endpoint_never_starts_watcher(monkeypatch) -> None:
    from unittest.mock import Mock

    import torch.distributed as dist

    from probeep_runtime import benchmark_toggle as toggle

    monkeypatch.setattr(toggle, "_rank", None)
    monkeypatch.setattr(toggle, "_world_size", None)
    monkeypatch.setattr(toggle, "_admission_disabled", True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    thread = Mock()
    monkeypatch.setattr(toggle.threading, "Thread", thread)
    monkeypatch.delenv("PROBEEP_BENCH_CONTROL_HOST", raising=False)
    monkeypatch.delenv("PROBEEP_BENCH_CONTROL_PORT", raising=False)
    assert toggle.admission_disabled()
    thread.assert_not_called()
    monkeypatch.setenv("PROBEEP_BENCH_CONTROL_HOST", "127.0.0.1")
    monkeypatch.setenv("PROBEEP_BENCH_CONTROL_PORT", "12345")
    assert toggle.admission_disabled()
    assert toggle.admission_disabled()
    thread.assert_called_once()
    thread.return_value.start.assert_called_once()


def test_cross_publish_gate_is_rank_uniform() -> None:
    """`replica_fp8_weights` is allocated per rank; gating the publish on it let
    one rank skip a layer its peers had already entered, and the mirrored batch
    stalled until the dispatch watchdog fired (addendum 125)."""
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    gate = source.index("if must_publish_cross_server(")
    block = source[gate:gate + 300]
    assert "replica_fp8_weights" not in block, block
    # and the gather must be sized from the run-level slot count
    entry = source.index("def _global_cross_transfers")
    gather = source[entry:source.index("def ", entry + 4)]
    assert "int(self.slots) - int(self.home)" in gather
    assert "replica_slots = int(self.replica_fp8_weights" not in gather


def test_cross_publish_keeps_a_bystander_rank_alive() -> None:
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    entry = source.index("def _publish_cross_server_pairs")
    block = source[entry:source.index("def _cross_publish_payload_bytes")]
    # A rank without replica banks still has to enter the batch, so the publish
    # must not return early on it; only the reap skips its own accounting.
    assert "if self.replica_fp8_weights is None:\n            # Bystander" not in block
    assert "staging_batches=banks_by_transfer" in block
    reap = source[source.index("def _reap_cross_server_publishes"):]
    reap = reap[:reap.index("def transfer_weight_batch")]
    assert "0 if self.replica_fp8_weights is None" in reap


def test_cross_publish_traces_the_batch_arity() -> None:
    """The mirrored endpoint batch must trace the number of MCCL operations."""
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    start = source.index("if cross_batch:")
    entry = source.index("self._cross_publish_batch_ops = len(requests)", start)
    assert "dist.batch_isend_irecv(requests)" in source[entry:entry + 240]
    assert "batch_ops=getattr(self, \"_cross_publish_batch_ops\", 0)" in source


def test_cross_publish_reuses_existing_metadata_group() -> None:
    """New MCCL communicators break the active DeepEP transport on MUSA."""
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    assert "_CROSS_MIGRATION_GROUP" not in source
    assert "_CROSS_MIGRATION_PAIR_GROUPS" not in source
    assert 'backend="mccl"' not in source
    gather = source[source.index("def _global_cross_transfers"):]
    gather = gather[:gather.index("\n    def ")]
    assert "group=self.metadata" in gather
    batch = source[source.index("def transfer_weight_batch"):]
    batch = batch[:batch.index("\n    def ")]
    assert 'p2p_group = getattr(self, "metadata", None)' in batch
    assert "process_group=p2p_group" in batch
    assert "dist.batch_isend_irecv(requests)" in batch
    assert "request.op(" in batch and "request.tensor" in batch


def test_sync_cross_publish_waits_for_device_quiescence() -> None:
    """Work.wait alone left an observable P2P tail that tripped DeepEP's CPU
    dispatch watchdog in production-clean mode."""
    source = _cross_experts_source()
    batch = source[source.index("def transfer_weight_batch"):]
    batch = batch[:batch.index("\n    def ")]
    assert "if migration_batch:" in batch
    assert "torch.musa.synchronize()" in batch


def test_migration_batch_defaults_to_mirrored_batched_p2p() -> None:
    """The default migration protocol remains the mirrored batch path."""
    source = _cross_experts_source()
    batch = source[source.index("def transfer_weight_batch"):]
    batch = batch[:batch.index("\n    def ")]
    post = batch[batch.index("if requests or cross_batch:"):]
    post = post[:post.index("if received:")]
    post_submit = post[:post.index("if defer_wait:")]
    assert "direct_cross_p2p" in post_submit
    assert "if cross_batch:" in post
    assert "dist.batch_isend_irecv(requests)" in post
    assert "all_gather_into_tensor" in post


def test_migration_direct_sparse_p2p_is_explicit_and_skips_dummy_collective() -> None:
    """The opt-in direct path posts only real endpoint operations."""
    source = _cross_experts_source()
    batch = source[source.index("def transfer_weight_batch"):]
    batch = batch[:batch.index("\n    def ")]
    direct = batch[batch.index("direct_cross_p2p"):]
    direct = direct[:direct.index("elif cross_batch:")]
    assert 'PROBEEP_CROSS_SERVER_DIRECT_P2P' in direct
    assert "request.op(" in direct
    assert "request.tensor" in direct
    assert "request.peer" in direct
    assert "request.group" in direct
    assert "padded_batch_edges" not in direct


def test_async_cross_publish_uses_a_dedicated_migration_stream() -> None:
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    assert "self.normal_cross_migration_stream = None" in source
    assert "def _cross_migration_stream(self)" in source
    assert "torch.musa.stream(migration_stream)" in source
    assert "contextlib.nullcontext()" in source


def test_async_publish_diagnostic_covers_post_wait_and_timeout_boundaries() -> None:
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    assert "SGLANG_CROSS_ASYNC_DIAGNOSTIC" in source
    for marker in ("post_state", "wait_enter", "ready", "timeout"):
        assert f'"{marker}"' in source
    assert "works_completed" in source
    assert "event_query" in source


def test_async_diagnostic_covers_metadata_collective_boundaries() -> None:
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    assert '"collective_enter"' in source
    assert '"collective_exit"' in source


def test_async_diagnostic_reports_warmup_and_steady_timeout_budgets() -> None:
    source = _cross_experts_source()
    diagnostic = source[source.index("def _cross_async_diagnostic"):
                        source.index("def _drain_cross_server_publishes")]
    assert "warmup_complete" in diagnostic
    assert "active_timeout_ms" in diagnostic
    assert "steady_timeout_ms" in diagnostic
    assert 'op="metadata_all_gather"' in source


def test_async_diagnostic_emits_actual_device_mismatch(monkeypatch, capsys) -> None:
    import json

    from probeep_runtime import musa_experts

    class Device(str):
        type = "musa"

    queries = []
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC_DIAGNOSTIC", "1")
    monkeypatch.setattr(musa_experts, "torch", SimpleNamespace(
        musa=SimpleNamespace(current_device=lambda: queries.append("current") or 0)))
    runtime = object.__new__(musa_experts.MusaExpertRuntime)
    runtime.device = Device("musa:1")
    runtime.stream = SimpleNamespace(device=Device("musa:1"))
    runtime.normal_cross_migration_stream = SimpleNamespace(device=Device("musa:0"))
    runtime._cross_async_diagnostic("posted")
    row = json.loads(capsys.readouterr().out.split(" ", 1)[1])
    assert row["runtime_device"] == row["consumer_stream_device"] == "musa:1"
    assert row["migration_stream_device"] == "musa:0"
    assert row["current_musa_device"] == 0
    assert row["current_musa_device_error"] is None
    assert queries == ["current"]
    assert runtime._cross_async_diag_budget == 31


def test_async_diagnostic_cpu_never_queries_musa(monkeypatch, capsys) -> None:
    import json
    import torch

    from probeep_runtime import musa_experts

    class ForbiddenMusa:
        def __getattribute__(self, name):
            raise AssertionError("CPU diagnostic must not query MUSA")

    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC_DIAGNOSTIC", "1")
    monkeypatch.setattr(musa_experts, "torch", SimpleNamespace(musa=ForbiddenMusa()))
    runtime = object.__new__(musa_experts.MusaExpertRuntime)
    runtime.device = torch.device("cpu")
    runtime.stream = SimpleNamespace(device=torch.device("cpu"))
    runtime._cross_async_diagnostic("posted")
    row = json.loads(capsys.readouterr().out.split(" ", 1)[1])
    assert row["runtime_device"] == row["consumer_stream_device"] == "cpu"
    assert row["migration_stream_device"] is None
    assert row["current_musa_device"] is None


def test_async_diagnostic_queries_stop_after_original_budget(monkeypatch, capsys) -> None:
    import json

    from probeep_runtime import musa_experts

    class Device(str):
        type = "musa"

    queries = []
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC_DIAGNOSTIC", "1")
    monkeypatch.setattr(musa_experts, "torch", SimpleNamespace(
        musa=SimpleNamespace(current_device=lambda: queries.append("current") or 1)))
    runtime = object.__new__(musa_experts.MusaExpertRuntime)
    runtime.device = Device("musa:1")
    state = {
        "works": [SimpleNamespace(is_completed=lambda: queries.append("work") or False)],
        "completion_event": SimpleNamespace(query=lambda: queries.append("event") or True),
    }
    for _ in range(33):
        runtime._cross_async_diagnostic("wait_enter", state)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 32
    assert runtime._cross_async_diag_budget == 0
    assert queries == ["work", "event", "current"] * 32
    assert all(json.loads(line.split(" ", 1)[1])["works_completed"] == [False]
               for line in lines)


def test_ready_to_collective_trace_has_separate_epochs() -> None:
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    assert "def _next_cross_collective_epoch" in source
    assert "collective_epoch=collective_epoch" in source
    assert "ready_epoch=getattr(self, \"_cross_ready_epoch\", 0)" in source
    assert "next_collective_epoch" in source
    assert "global _CROSS_COLLECTIVE_EPOCH" in source
    assert "global _CROSS_READY_EPOCH" in source


def test_async_failure_family_trace_carries_work_and_drain_state() -> None:
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    prefill = (_pathlib.Path(__file__).resolve().parent / "sglang_prefill.py").read_text()
    for marker in ("work_debug", "pending_requests_before",
                   "pending_requests_after", '"abandon"'):
        assert marker in source
    assert "SGLANG_CROSS_ASYNC_DRAIN" in prefill


def test_layer_limit_uses_stable_model_layer_id() -> None:
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "sglang_prefill.py").read_text()
    assert "runtime.normal_moe_layer_index = normal_moe_layer_ordinal(" in source


def test_first_moe_layer_with_nonzero_id_gets_ordinal_zero() -> None:
    from probeep_runtime.expert_migration import normal_moe_layer_ordinal

    state = {}
    assert normal_moe_layer_ordinal(state, 2) == 0
    assert normal_moe_layer_ordinal(state, 2) == 0
    assert normal_moe_layer_ordinal(state, 3) == 1
    assert normal_moe_layer_ordinal(state, 2) == 0


def test_interleaved_batches_keep_independent_layer_ordinals() -> None:
    from probeep_runtime.expert_migration import normal_moe_layer_ordinal

    state = {}
    assert normal_moe_layer_ordinal(state, 2, batch_key="a") == 0
    assert normal_moe_layer_ordinal(state, 3, batch_key="a") == 1
    assert normal_moe_layer_ordinal(state, 2, batch_key="b") == 0
    assert normal_moe_layer_ordinal(state, 3, batch_key="b") == 1
    assert normal_moe_layer_ordinal(state, 3, batch_key="a") == 1


def test_async_cross_publish_orders_payload_with_a_stream_event() -> None:
    """A completed MCCL Work is not by itself a consumer-stream dependency."""
    source = _cross_experts_source()
    publish = source[source.index("def _publish_cross_server_pairs"):
                     source.index("def _cross_publish_payload_bytes")]
    assert 'state["completion_event"] = completion_event' in publish
    assert "completion_event.record(migration_stream)" in publish
    reap = source[source.index("def _reap_cross_server_publishes"):
                  source.index("def transfer_weight_batch")]
    assert "completion_event.query()" in reap
    assert "self.stream.wait_event(completion_event)" in reap
    assert "publish_stream_timeout" in reap
    assert "torch.musa.synchronize()" not in reap


def test_async_cross_collective_wait_avoids_device_wide_fence() -> None:
    """A completed publish orders the consumer stream without stalling the device."""
    source = _cross_experts_source()
    wait = source[source.index(
        "def _wait_cross_server_publishes_before_collective"):
        source.index("def transfer_weight_batch")]
    assert "self.stream.wait_event(completion_event)" in wait
    assert "torch.musa.synchronize(self.device)" not in wait


def test_cross_async_has_bounded_first_publish_warmup_only() -> None:
    """Cold communicator warm-up gets a bounded allowance; steady publishes do not."""
    source = _cross_experts_source()
    timeout = source[source.index(
        "def _cross_server_pair_timeout_seconds"):
        source.index("def _next_cross_collective_epoch")]
    assert "PROBEEP_CROSS_SERVER_WARMUP_TIMEOUT_MS" in timeout
    assert "_cross_async_warmup_complete" in timeout
    assert '"PROBEEP_CROSS_SERVER_PUBLISH_TIMEOUT_MS", "2000"' in timeout
    assert "warmup_ms = max(steady_ms" in timeout
    assert "include_warmup=False" in source


def test_cross_async_warmup_budget_returns_to_steady_deadline(monkeypatch) -> None:
    from probeep_runtime.musa_experts import MusaExpertRuntime

    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC", "1")
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_PUBLISH_TIMEOUT_MS", "2000")
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_WARMUP_TIMEOUT_MS", "8000")
    runtime = MusaExpertRuntime.__new__(MusaExpertRuntime)
    assert runtime._cross_server_pair_timeout_seconds() == 8.0
    runtime._cross_async_warmup_complete = True
    assert runtime._cross_server_pair_timeout_seconds() == 2.0
    assert runtime._cross_server_pair_timeout_seconds(include_warmup=False) == 2.0


def test_async_cross_publish_is_posted_after_the_ffn_consumer() -> None:
    """Cross P2P must not contend with the current layer's DeepEP dispatch."""
    import pathlib as _pathlib

    experts = _cross_experts_source()
    sync = experts[experts.index("def sync_weights"):
                   experts.index("def wait_normal_weights")]
    assert "async_cross_transfer" in sync
    assert "copied = self._join_cross_server_publish(update)" in sync
    post = experts[experts.index("def post_normal_cross_migration"):
                   experts.index("def release_normal_data_plane")]
    assert "_normal_cross_deferred_registered" in post
    assert "if not getattr(self, \"_normal_cross_deferred_registered\", False)" in post
    assert "defer_async=False" in post
    join = experts[experts.index("def _join_cross_server_publish"):
                   experts.index("def _cross_publish_payload_bytes")]
    assert "self._normal_cross_deferred_registered = True" in join
    consumer_path = (
        _pathlib.Path(__file__).resolve().parent / "sglang_prefill.py"
    ).read_text()
    finish = consumer_path.index(
        "binding.finish_consumer(runtime, consumer)")
    post_call = consumer_path.index("post_cross()", finish)
    assert post_call > finish


def test_cross_publish_traces_the_built_ops() -> None:
    """`batch_ops` is 0 on every rank: the batch is never posted, so the publish
    moves no bytes.  One trace must show which transfer branch produced nothing."""
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    entry = source.rindex("SGLANG_CROSS_SERVER_OPS")
    block = source[entry - 200:entry + 900]
    for field in ("transfers=", "requests=", "packed=", "home_bank=",
                  "replica_bank=", "storage=", "banks=", "p2p="):
        assert field in block, field
    assert "requests=len(requests)" in block


def test_expert_migration_has_no_duplicate_definitions() -> None:
    """The module carried a second copy of its whole body (lines 1092+).  A
    shadowed second definition silently reverted earlier edits, so the tail copy
    is gone and must not come back."""
    import collections
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "expert_migration.py").read_text()
    names = [line.split("(")[0].split()[1]
             for line in source.splitlines()
             if line.startswith(("def ", "class "))]
    duplicates = [name for name, count in collections.Counter(names).items()
                  if count > 1]
    assert not duplicates, duplicates


def test_plan_trace_reports_the_cross_cap() -> None:
    """A cell must be able to separate "env never arrived" from "the plan
    builder undid the truncation" (addendum 127)."""
    import pathlib as _pathlib

    root = _pathlib.Path(__file__).resolve().parent
    experts = (root / "musa_experts.py").read_text()
    trace = experts[experts.index("SGLANG_NORMAL_PLAN"):][:1000]
    for field in ("cross_limit", "cross_admitted", "cross_transfers"):
        assert field in trace, field
    migration = (root / "expert_migration.py").read_text()
    report = migration[migration.index("cross_limit=limit"):][:400]
    assert "cross_admitted=len(admitted)" in report
    assert "cross_transfers=cross_transfers" in report


def _cross_experts_source():
    import pathlib as _pathlib

    return (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()


def test_cross_publish_posts_without_waiting() -> None:
    """The publish must not sit in the FFN path: it posts with defer_wait and
    records the work for a later, non-blocking reap."""
    source = _cross_experts_source()
    head = source[source.index("def _publish_cross_server_pairs"):
                  source.index("def _cross_publish_payload_bytes")]
    assert "staging_batches=banks_by_transfer" in head
    assert "_cross_pending_batches.append" in head
    assert "request.wait()" not in head


def test_cross_publish_skips_bytes_already_committed() -> None:
    """One publish carries every layer's bank, so re-posting the same pair on
    each layer is pure waste - and it was 45x the traffic."""
    source = _cross_experts_source()
    head = source[source.index("def _cross_publish_todo"):
                  source.index("def _reap_cross_server_publishes")]
    assert "_cross_ready_slots" in head
    # Posted, not ready: readiness only lands on the destination, so the sender
    # must dedupe on the rank-identical posted set (r87).
    assert "self._cross_posted_pairs.get(" in head
    assert "!= (int(item[2]), version)" in head


def test_cross_route_falls_back_to_owner_until_ready() -> None:
    source = _cross_experts_source()
    build = source[source.index("ranks_per_server_choices = int(os.environ.get("):
                   source.index("flat, max_choices = choice_table_rows(")]
    assert "_cross_slot_ready" in build
    assert "continue" in build


def test_reap_marks_ready_only_completed_work() -> None:
    source = _cross_experts_source()
    reap = source[source.index("def _reap_cross_server_publishes"):][:8000]
    assert "work.is_completed()" in reap
    assert "_cross_ready_slots.add" in reap
    assert reap.index("work.is_completed()") < reap.index("_cross_ready_slots.add")
    assert "_abandon_cross_server_publish" in reap


def test_reap_propagates_query_complete_work_error_without_releasing_storage() -> None:
    import time

    import pytest
    import torch

    from probeep_runtime.musa_experts import MusaExpertRuntime

    async_error = RuntimeError("MCCL asynchronous send failure after completion query")

    class FailedWork:
        def is_completed(self):
            return True

        def wait(self, *args, **kwargs):
            raise async_error

    runtime = MusaExpertRuntime.__new__(MusaExpertRuntime)
    runtime.rank, runtime.home = 1, 2
    runtime.replica_fp8_weights = ((torch.zeros(1, 1), torch.ones(1, 1)),)
    runtime._cross_publish_weight_version = 7
    runtime._cross_ready_slots = set()
    runtime._cross_ready_experts = {}
    runtime._cross_publish_payload_bytes = lambda slot: BANK
    staging, source_banks = [object()], object()
    state = dict(works=[FailedWork()], transfers=((1, 2, 0),),
                 staging=staging, source_banks=source_banks,
                 destination_banks=runtime.replica_fp8_weights,
                 weight_version=7, posting_complete=True,
                 deadline=time.monotonic() + 30)
    pending = runtime._cross_pending_batches = [state]

    with pytest.raises(RuntimeError, match="MCCL asynchronous send failure") as raised:
        runtime._reap_cross_server_publishes()

    assert raised.value is async_error
    assert runtime._cross_ready_slots == set()
    assert runtime._cross_ready_experts == {}
    assert runtime._cross_pending_batches is pending and pending == [state]
    assert state["staging"] is staging and state["source_banks"] is source_banks
    assert state["destination_banks"] is runtime.replica_fp8_weights


def _cross_reap_work_fixture(work):
    import torch

    from probeep_runtime.musa_experts import MusaExpertRuntime

    runtime = MusaExpertRuntime.__new__(MusaExpertRuntime)
    runtime.rank, runtime.home, runtime.metadata = 1, 2, None
    runtime.replica_fp8_weights = ((torch.zeros(1, 1), torch.ones(1, 1)),)
    runtime._cross_publish_weight_version = 7
    runtime._cross_ready_slots = set()
    runtime._cross_ready_experts = {}
    runtime._cross_publish_payload_bytes = lambda slot: BANK
    runtime._cross_async_diagnostic = lambda *args, **kwargs: None
    state = dict(works=[work], transfers=((1, 2, 0),),
                 staging=[object()], source_banks=object(),
                 destination_banks=runtime.replica_fp8_weights,
                 weight_version=7, posting_complete=True, deadline=float("inf"))
    runtime._cross_pending_batches = [state]
    return runtime, state


def test_reap_rejects_completed_work_with_unsuccessful_wait() -> None:
    import pytest

    work = SimpleNamespace(is_completed=lambda: True, wait=lambda: False)
    runtime, state = _cross_reap_work_fixture(work)
    pending = runtime._cross_pending_batches
    staging, source_banks = state["staging"], state["source_banks"]

    with pytest.raises(RuntimeError, match="Work did not succeed"):
        runtime._reap_cross_server_publishes()

    assert runtime._cross_ready_slots == set()
    assert runtime._cross_ready_experts == {}
    assert runtime._cross_pending_batches is pending and pending == [state]
    assert state["staging"] is staging and state["source_banks"] is source_banks
    assert not state.get("works_confirmed", False)


def test_wait_then_reap_confirms_completed_work_only_once() -> None:
    calls = []
    work = SimpleNamespace(is_completed=lambda: True,
                           wait=lambda: calls.append("wait") or True)
    runtime, state = _cross_reap_work_fixture(work)

    assert runtime._wait_cross_server_publishes_before_collective() == BANK
    assert calls == ["wait"] and state["works_confirmed"] is True
    assert runtime._cross_pending_batches == []
    assert runtime._cross_ready_slots == {(1, 2)}
    assert runtime._cross_ready_experts == {(1, 2): (0, 7)}
    assert runtime._reap_cross_server_publishes() == 0
    assert runtime._wait_cross_server_publishes_before_collective() == 0
    assert calls == ["wait"]


def test_reap_does_not_wait_on_live_work() -> None:
    import pytest

    work = SimpleNamespace(is_completed=lambda: False,
                           wait=lambda: pytest.fail("must not wait on live Work"))
    runtime, state = _cross_reap_work_fixture(work)

    assert runtime._reap_cross_server_publishes() == 0
    assert runtime._cross_pending_batches == [state]
    assert runtime._cross_ready_slots == set()
    assert runtime._cross_ready_experts == {}
    assert not state.get("works_confirmed", False)


def test_abandon_revokes_visibility_without_dropping_inflight_storage() -> None:
    source = _cross_experts_source()
    abandon = source[source.index("def _abandon_cross_server_publish"):
                     source.index("def _cross_server_staging_sets")]
    assert "_cross_pending_batches = []" not in abandon
    assert "_cross_pending_publish = None" not in abandon
    assert "_cross_ready_slots = set()" in abandon
    assert "_cross_ready_experts = {}" in abandon
    assert "raise RuntimeError" in abandon


def test_cross_async_state_is_lazily_initialised() -> None:
    """The runtime has several construction paths; a missing attribute here
    killed a whole cell at the first publish (r72)."""
    source = _cross_experts_source()
    head = source[source.index("def _cross_publish_bookkeeping"):
                  source.index("def _cross_server_pair_timeout_seconds")]
    assert 'if not hasattr(self, "_cross_ready_slots"):' in head
    assert "_cross_publish_runtimes" in head
    assert "pending_key = (self.rank, self.world)" in head
    assert 'getattr(self, "_cross_reaped_bytes", 0)' in source


def test_each_inflight_cross_transfer_owns_its_staging() -> None:
    """Pending completion differs by rank, so it cannot gate the next layer.
    Each local send instead owns a private staging set until it is reaped."""
    source = _cross_experts_source()
    post = source[source.index("# Post and return"):
                  source.index("def _cross_publish_payload_bytes")]
    assert "_cross_server_staging_sets(len(owner_indices))" in post
    assert "staging_by_index = dict(zip(owner_indices, sets))" in post
    assert "state = dict(works=works" in post


def test_staging_pool_does_not_reuse_pending_banks() -> None:
    """A later layer must allocate/reuse only banks not held by a pending post."""
    source = _cross_experts_source()
    staging = source[source.index("def _cross_server_staging_sets"):
                     source.index("def _cross_publish_plan_for_generation")]
    assert 'pending = getattr(self, "_cross_pending_batches", ()) or ()' in staging
    assert 'id(staging)' in staging
    assert 'state.get("staging") or ()' in staging
    assert 'id(staging) not in leased' in staging
    assert 'return available[:count]' in staging


def test_cross_migration_stream_requests_high_priority_with_compat_fallback() -> None:
    """Async migration should use a high-priority copy stream when supported."""
    source = _cross_experts_source()
    stream = source[source.index("def _cross_migration_stream"):
                    source.index("def _reap_cross_server_publishes")]
    assert "torch.musa.Stream(priority=-1)" in stream
    assert "except TypeError:" in stream
    assert "torch.musa.Stream()" in stream


def test_layer_limit_keeps_late_layers_on_the_owner() -> None:
    """PROBEEP_NORMAL_LAYER_LIMIT must be a pure function of the layer ordinal so
    a limited probe stays collective-uniform on both machines."""
    import os as _os

    from probeep_runtime.expert_migration import (
        cross_server_layer_enabled, cross_server_layer_limit)
    _os.environ.pop("PROBEEP_NORMAL_LAYER_LIMIT", None)
    assert cross_server_layer_limit() == 0
    assert cross_server_layer_enabled(True, 44) is True
    _os.environ["PROBEEP_NORMAL_LAYER_LIMIT"] = "2"
    try:
        assert cross_server_layer_limit() == 2
        assert cross_server_layer_enabled(True, 0) is True
        assert cross_server_layer_enabled(True, 1) is True
        assert cross_server_layer_enabled(True, 2) is False
        assert cross_server_layer_enabled(True, 3) is False
        assert cross_server_layer_enabled(False, 0) is False
    finally:
        _os.environ.pop("PROBEEP_NORMAL_LAYER_LIMIT", None)


def test_layer_ordinal_is_shared_across_runtime_objects() -> None:
    from probeep_runtime.expert_migration import normal_moe_layer_ordinal

    state = {}
    assert normal_moe_layer_ordinal(state, 14) == 0
    assert normal_moe_layer_ordinal(state, 14) == 0
    assert normal_moe_layer_ordinal(state, 15) == 1
    assert normal_moe_layer_ordinal(state, 16) == 2
    assert normal_moe_layer_ordinal(state, 14) == 0


def test_layer_limit_is_wired_into_plan_and_publish() -> None:
    source = _cross_experts_source()
    plan_start = source.index("if self.uses_cross_server_now():")
    plan = source[plan_start:plan_start + 800]
    assert "self.uses_cross_server_now()" in plan
    publish = source[source.index("self.uses_cross_server_now()",
                                  plan_start + 1) - 200:]
    publish = publish[:publish.index("must_publish_cross_server(") + 120]
    assert "self.uses_cross_server_now()" in publish


def test_layer_limit_reserves_late_layers_for_the_same_node_ipc_plane() -> None:
    """A cross-layer limit must select one data plane per layer.

    The cross publisher and IPC cache cannot own the same replica bank in one
    layer.  A bounded cross prefix therefore owns the cross plane while every
    later layer remains eligible for the same-node IPC/prefetch plane.
    """
    import pathlib as _pathlib

    from probeep_runtime.expert_migration import cross_server_layer_enabled

    assert may_create_ipc_plane(cross_server_layer_enabled(True, 0, 2)) is False
    assert may_create_ipc_plane(cross_server_layer_enabled(True, 1, 2)) is False
    assert may_create_ipc_plane(cross_server_layer_enabled(True, 2, 2)) is True

    runtime_source = (
        _pathlib.Path(__file__).resolve().parent / "musa_experts.py"
    ).read_text()
    gate = runtime_source[
        runtime_source.index("def uses_cross_server_now("):
        runtime_source.index("def _cross_server_plan_mode")
    ]
    assert "cross_server_layer_enabled(" in gate
    assert 'getattr(self, "normal_moe_layer_index", 0)' in gate

    transfer = runtime_source[
        runtime_source.index("    def transfer_weights("):
        runtime_source.index("    def _join_cross_server_publish(")
    ]
    assert "if self.uses_cross_server_now():" in transfer

    prefill_source = (
        _pathlib.Path(__file__).resolve().parent / "sglang_prefill.py"
    ).read_text()
    data_plane = prefill_source[
        prefill_source.index("    def _init_replica_data_plane("):
        prefill_source.index("    def _dispatch_a(")
    ]
    assert "runtime.uses_cross_server_now()" in data_plane
    assert 'normal_cross_server_enabled", False)' not in data_plane


def test_runtime_layer_plane_selection_matches_the_limit(monkeypatch) -> None:
    from probeep_runtime.musa_experts import MusaExpertRuntime

    runtime = MusaExpertRuntime.__new__(MusaExpertRuntime)
    runtime.normal_cross_server_enabled = True
    runtime.normal_moe_layer_index = 0
    runtime._cross_server_enabled_now = lambda: True
    monkeypatch.setenv("PROBEEP_NORMAL_LAYER_LIMIT", "2")
    runtime.normal_moe_layer_index = 0
    assert runtime.uses_cross_server_now() is True
    runtime.normal_moe_layer_index = 1
    assert runtime.uses_cross_server_now() is True
    runtime.normal_moe_layer_index = 2
    assert runtime.uses_cross_server_now() is False
    runtime._cross_server_enabled_now = lambda: False
    runtime.normal_moe_layer_index = 0
    assert runtime.uses_cross_server_now() is False


def test_noadmit_arm_disables_cross_plane_before_collective(monkeypatch) -> None:
    from probeep_runtime import benchmark_toggle
    from probeep_runtime.musa_experts import MusaExpertRuntime

    runtime = MusaExpertRuntime.__new__(MusaExpertRuntime)
    runtime.normal_cross_server_enabled = True
    runtime._cross_server_enabled_now = MusaExpertRuntime._cross_server_enabled_now.__get__(runtime)
    monkeypatch.setattr(runtime, "normal_cross_server_enabled", True)
    monkeypatch.setattr(benchmark_toggle, "admission_disabled", lambda: True)
    monkeypatch.setattr(
        "probeep_runtime.musa_experts.cross_server_migration_switch",
        lambda: "1",
    )
    assert runtime._cross_server_enabled_now() is False
    assert runtime.uses_cross_server_now() is False


def test_non_cross_layer_reaps_a_pending_cross_publication() -> None:
    from probeep_runtime.musa_experts import MusaExpertRuntime

    runtime = MusaExpertRuntime.__new__(MusaExpertRuntime)
    runtime.uses_cross_server_now = lambda: False
    runtime._reap_cross_server_publishes = lambda: 7
    assert runtime._join_cross_server_publish() == 7


def test_layer_ordinal_advances_only_on_a_new_layer() -> None:
    """The no-identity mapping is stable across interleaved forward batches."""
    from probeep_runtime.expert_migration import normal_moe_layer_ordinal

    state = {}
    assert [normal_moe_layer_ordinal(state, value) for value in [0, 1, 2]] == [0, 1, 2]
    state = {}
    assert [normal_moe_layer_ordinal(state, value) for value in [3, 3, 3]] == [0, 0, 0]
    state = {}
    assert [normal_moe_layer_ordinal(state, value) for value in [3, 3, 4, 4]] == [0, 0, 1, 1]
    state = {}
    assert [normal_moe_layer_ordinal(state, value) for value in [2, 3, 0]] == [0, 1, 2]


def test_no_identity_mapping_survives_interleaved_batches() -> None:
    from probeep_runtime.expert_migration import normal_moe_layer_ordinal

    state = {}
    assert [normal_moe_layer_ordinal(state, value) for value in [2, 3, 2, 3]] == [0, 1, 0, 1]


def test_layer_ordinal_isolated_per_batch() -> None:
    from probeep_runtime.expert_migration import normal_moe_layer_ordinal

    state = {}
    assert normal_moe_layer_ordinal(state, 14, batch_key="a") == 0
    assert normal_moe_layer_ordinal(state, 15, batch_key="a") == 1
    assert normal_moe_layer_ordinal(state, 14, batch_key="b") == 0
    assert normal_moe_layer_ordinal(state, 16, batch_key="a") == 2
    assert normal_moe_layer_ordinal(state, 15, batch_key="b") == 1


def test_async_publish_is_opt_in() -> None:
    """Deferring the wait leaves MCCL reading the home bank, which the next layer
    rewrites; the synchronous publish is therefore the default."""
    source = _cross_experts_source()
    head = source[source.index("def _publish_cross_server_pairs"):
                  source.index("def _cross_publish_payload_bytes")]
    guard = head.index('PROBEEP_CROSS_SERVER_ASYNC')
    # The synchronous post is the default and must stay the default; the
    # comment above it grew, so search the whole guarded branch.
    branch = head[guard:]
    branch = branch[:branch.index('return copied')]
    assert 'defer_wait=False' in branch
    assert "migration_batch=True" in branch


def test_cross_pair_cap_bounds_what_is_ever_published() -> None:
    """The planner always places eight cross replicas; capping how many are ever
    published keeps the rest on the owner without touching the kernel."""
    source = _cross_experts_source()
    head = source[source.index("def _cross_publish_todo"):
                  source.index("def _reap_cross_server_publishes")]
    assert "PROBEEP_CROSS_SERVER_MAX_PAIRS" in head
    cap = head[head.index("PROBEEP_CROSS_SERVER_MAX_PAIRS"):]
    assert "budget = pair_cap - posted_cross" in cap
    assert "not crosses(item[0], item[2])" in cap


def test_cross_pair_cap_negative_publishes_nothing() -> None:
    """-1 is the diagnostic that separates a planner fault from a publish fault:
    the placement is real, the bytes never move, the owner serves every token."""
    source = _cross_experts_source()
    head = source[source.index("def _cross_publish_todo"):
                  source.index("def _reap_cross_server_publishes")]
    assert "if pair_cap < 0:" in head
    block = head[head.index("if pair_cap < 0:"):head.index("if pair_cap > 0:")]
    assert "return []" in block
    assert "_cross_publish_diagnostic_no_bytes" in block


def test_python_cross_placement_fills_the_starved_side() -> None:
    """The compiled planner is gone; the placement must be derivable in python
    from the all-gathered counts (addendum 132)."""
    from probeep_runtime.expert_migration import plan_cross_replicas

    home, world, slots, rps = 16, 16, 16, 8
    rows = [[-1] * slots for _ in range(world)]
    counts = [[0] * (home * world) for _ in range(world)]
    # rank 0 is starved and routes everything to experts owned by rank 8.
    for expert in range(8 * home, 8 * home + 4):
        counts[0][expert] = 500
    placed = plan_cross_replicas(rows, counts, home, slots, rps)
    cross = [(destination, expert)
             for destination, row in enumerate(placed)
             for expert in row
             if expert >= 0
             and (expert // home) // rps != destination // rps]
    assert cross, "no cross-rack replica was placed"
    destinations = {destination for destination, _ in cross}
    assert destinations <= set(range(rps)), destinations
    # a local expert is never placed as a cross replica
    for destination, expert in cross:
        assert (expert // home) // rps != destination // rps


def test_python_cross_placement_respects_a_cap() -> None:
    from probeep_runtime.expert_migration import plan_cross_replicas

    home, world, slots, rps = 16, 16, 16, 8
    rows = [[-1] * slots for _ in range(world)]
    counts = [[0] * (home * world) for _ in range(world)]
    for expert in range(8 * home, 8 * home + 4):
        counts[1][expert] = 500
    placed = plan_cross_replicas(rows, counts, home, slots, rps, 2)
    placed_count = sum(1 for row in placed for expert in row if expert >= 0)
    assert placed_count <= 2


def test_compiled_cross_planner_is_gone() -> None:
    """Two placement paths must never coexist."""
    source = _cross_experts_source()
    assert "self.planner.plan_cross_server(" not in source
    assert "plan_cross_replicas(" in source


def test_unready_cross_rows_are_resolved_before_admission() -> None:
    """Superseded: rows must reach the admission so the publisher knows what to
    send, and readiness is enforced on the route map instead (r83)."""
    source = _cross_experts_source()
    admit = source.index("admit_normal_replicas(")
    after = source[admit:admit + 3000]
    assert "self.cache.resolve_ready_routes(" in after
    assert "expert=update.residents[destination][slot - self.home]" in after



def test_placement_is_always_full_and_only_the_bytes_are_capped() -> None:
    """Capping the placement would hide destinations from the route table; the
    cap belongs to the publish."""
    source = _cross_experts_source()
    head = source[source.index("def _cross_server_placement_limit"):
                  source.index("def _publish_cross_server_pairs")]
    assert "return 0" in head
    publish = source[source.index("def _cross_server_pair_cap"):
                      source.index("def _cross_server_pair_timeout_seconds")]
    assert 'PROBEEP_CROSS_SERVER_MAX_PAIRS", self.topk' in publish



def test_unready_cross_slots_are_rewritten_to_the_owner_in_the_route_map() -> None:
    """The admission must still see every placed row (otherwise the publisher
    has nothing to send), and the fallback belongs to the route map instead."""
    source = _cross_experts_source()
    assert "dropped=0" not in source
    start = source.index("SGLANG_CROSS_SERVER_PENDING")
    block = source[start - 2000:start + 200]
    assert "self.cache.resolve_ready_routes(" in block
    assert "weight_version=weight_version" in block
    # the admission still gets the placed rows untouched
    admit = source.index("admit_normal_replicas(")
    tail = source[admit:admit + 400]
    assert "requested" in tail


def test_cross_rows_get_their_demand_from_the_counts() -> None:
    """The kernel's slot counts do not describe a python-placed row, so pricing
    saw zero demand and the admission never moved a byte (r82/r83)."""
    source = _cross_experts_source()
    start = source.index("SGLANG_CROSS_SERVER_DEMAND")
    head = source[start - 2200:start + 400]
    sync = source[source.index("def sync_weights"):start]
    assert "include_demand=need_demand" in sync
    assert "demand = metadata[4] if need_demand else None" in sync
    assert "self.counts.cpu()" not in head
    assert "assigned[destination][slot] = int(count)" in head


def test_synchronous_publish_reports_each_landed_copy() -> None:
    """The sync batch is finished when it returns, so it must emit the same
    SGLANG_CROSS_SERVER_COPY line the deferred reap emits - otherwise a working
    publish looks like zero bytes on every probe (r85)."""
    source = _cross_experts_source()
    start = source.index("def _publish_cross_server_pairs")
    head = source[start:source.index("\n    def ", start + 10)]
    sync = head[head.index("PROBEEP_CROSS_SERVER_ASYNC"):]
    assert "SGLANG_CROSS_SERVER_COPY" in sync
    assert '"deferred=False"' in sync or "deferred=False" in sync
    assert "_cross_publish_payload_bytes(" in sync
    # replica-local index, not the executor's global slot
    assert "int(slot) - int(self.home)" in sync
    assert "self._cross_ready_slots.add(" in sync


def test_pending_publish_does_not_fork_the_next_layer_decision() -> None:
    """`_cross_pending_batches` completes at different times per rank. Using it
    to return an empty todo makes some ranks skip a collective that peers enter."""
    source = _cross_experts_source()
    todo = source[source.index("def _cross_publish_todo("):]
    todo = todo[:todo.index("\n    def ")]
    assert "if self._cross_pending_batches:\n            return []" not in todo


def test_async_publish_sends_from_a_staged_copy() -> None:
    """The deferred MCCL send must not read the home bank: the next layer's
    quantize rewrites it and the device aborts (r73/r74).  The staged copy is
    also what the single-row remap depends on (the transfer names home slot 0)."""
    source = _cross_experts_source()
    start = source.index("def _publish_cross_server_pairs")
    head = source[start:source.index("\n    def ", start + 10)]
    post = head[head.index("PROBEEP_CROSS_SERVER_ASYNC"):]
    assert "_cross_server_staging_sets(" in post
    assert "staged_packed.copy_(packed[home_slot], non_blocking=True)" in post
    assert "staging_batches=banks_by_transfer" in post
    assert "migration_batch=True" in post
    assert "staging=staged" in post
    async_post = post[post.index("# Post and return"):]
    assert async_post.count("self.transfer_weight_batch(") == 1


def test_copy_trace_only_uses_completed_destination_slots() -> None:
    """Owner ranks can finish a publish with no local destination row. Trace
    must not reuse an unbound loop variable from the previous completed item."""
    source = _cross_experts_source()
    reap = source[source.index("def _reap_cross_server_publishes"):]
    reap = reap[:reap.index("def transfer_weight_batch")]
    completed = reap[reap.index("for destination, slot, expert, payload_bytes in completed:"):]
    assert completed.index("if trace:") < completed.index("posted_at = state.get")
    assert "SGLANG_CROSS_SERVER_COPY" in completed


def test_staging_is_a_bank_shaped_source_and_batch_accepts_it() -> None:
    source = _cross_experts_source()
    batch = source[source.index("def transfer_weight_batch"):]
    batch = batch[:batch.index("\n    def ")]
    assert "staging=None" in batch
    assert "migration_batch=False" in batch
    assert "home_weights_by_transfer=staging_batches" in batch
    # Staging replaces only the selected canonical send bank; destinations
    # retain the same transfer representation as ordinary normal copies.
    assert "home_weights = staging" in batch
    assert "self.fp8_transfer_banks if self.fp8_transfer_banks is not None" in batch
    pool = source[source.index("def _cross_server_staging_sets"):]
    pool = pool[:pool.index("\n    def ")]
    assert "torch.empty_like(home_packed[0])" in pool


def test_every_rank_enters_the_mirrored_cross_batch() -> None:
    """A rank without a local endpoint is still a bystander in the 16-rank
    collective. Returning before the batch left its peers waiting for 180 s."""
    source = _cross_experts_source()
    publish = source[source.index("def _publish_cross_server_pairs"):]
    publish = publish[:publish.index("\n    def ")]
    assert "if not local_endpoint:\n            return" not in publish
    assert "migration_batch=True" in publish


def test_the_publish_cap_counts_what_this_layer_posted_on_any_rank() -> None:
    """The cap must use the rank-identical posted set, not the per-rank ready
    set: readiness lands only on the destination, so the owner re-posted the
    same 25 MB on every layer while the cap looked satisfied (r87)."""
    source = _cross_experts_source()
    # The posted set and its version reset have one owner; the todo reads it,
    # so both bodies are one region for these assertions.
    todo = source[source.index("def _cross_publish_bookkeeping"):]
    todo = todo[:todo.index("def _cross_server_pair_timeout_seconds")]
    assert "_cross_posted_pairs" in todo
    assert "budget = pair_cap - posted_cross" in todo
    pairs = source[source.index("def _publish_cross_server_pairs"):]
    pairs = pairs[:pairs.index("\n    def ")]
    assert "self._cross_posted_pairs[key] = (" in pairs
    assert "self._cross_published_total" in pairs


def test_a_marker_file_turns_the_publish_off_within_a_run() -> None:
    """Same-cell A/B: interleaving both arms needs a live switch, not a second
    launch, or the two arms land in different clock/thermal windows."""
    source = _cross_experts_source()
    # The posted set and its version reset have one owner; the todo reads it,
    # so both bodies are one region for these assertions.
    todo = source[source.index("def _cross_publish_bookkeeping"):]
    todo = todo[:todo.index("def _cross_server_pair_timeout_seconds")]
    assert 'PROBEEP_CROSS_SERVER_OFF_FILE' in todo
    assert "os.path.exists(toggle)" in todo
    # It must be read per call (per layer), not cached at construction.
    assert "os.environ.get" in todo


def _cache_source() -> str:
    path = pathlib.Path(__file__).with_name("musa_replica_cache.py")
    return path.read_text()


def test_endogenous_pricing_is_opt_in_and_reported() -> None:
    """The price must be fittable from the pair's own frames, and the mode has to
    be named in the log so a cell can say which price it ran."""
    source = _cache_source()
    assert 'PROBEEP_ADMISSION_COSTS' in source
    assert '"endogenous"' in source and '"report"' in source
    assert "[ADMISSION_METER] source=measured" in source


def test_report_mode_prints_both_prices_and_never_changes_the_decision() -> None:
    """One cell must be able to compare the measured price with the shipped one
    without the comparison itself changing what gets admitted."""
    source = _cache_source()
    assert "[ADMISSION_METER_REPORT]" in source
    assert "measured_transfer_ms=" in source and "profile_transfer_ms=" in source
    # The measured price may only replace `costs` outside report mode: the report
    # branch runs up to its `else:`, and that branch must not overwrite the price.
    block = source[source.index('if self.cost_source_name == "report":'):]
    block = block[:block.index("            else:\n                costs = measured")]
    assert "costs = measured" not in block
    # ...and an unidentifiable fit falls back to the profile instead of refusing.
    warm = source[source.index('if measured is None')::]
    warm = warm[:warm.index('if self.cost_source_name == "report":')]
    assert "costs" not in warm.replace("# ", "")


def test_noise_floor_is_two_mad_of_its_own_samples() -> None:
    """The floor must be the spread of this pair's frames, not a table."""
    from probeep_runtime.expert_migration import noise_floor_ms
    steady = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert noise_floor_ms(steady) < 1e-5
    wobbly = [1.0, 1.0, 3.0, 1.0, 1.0, 3.0, 1.0, 1.0]
    # 2 * max(MAD, mean absolute deviation): the wobble is 0.5 on average here,
    # so the floor lands at 1.0 - the point is that it tracks the spread at all.
    assert noise_floor_ms(wobbly) >= 1.0
    noisier = [1.0, 6.0, 1.0, 6.0, 1.0, 6.0, 1.0, 6.0]
    assert noise_floor_ms(noisier) > noise_floor_ms(wobbly)
    # No samples is "cannot resolve anything yet", never a silent zero crossing.
    assert noise_floor_ms([]) > 0.0


def test_fitted_noise_gate_uses_the_profile_until_it_has_samples() -> None:
    from probeep_runtime.expert_migration import FittedNoiseGate
    gate = FittedNoiseGate(min_samples=4)
    assert not gate.ready
    assert gate.floor_ms(fallback=0.25) == 0.25
    for value in (1.0, 1.0, 1.0, 1.0):
        gate.record_frame(value)
    assert gate.ready
    # A steady pair resolves sub-microsecond differences; the fallback is not
    # inflated just because the gate is ready.
    assert gate.floor_ms(fallback=0.25) == 0.25
    for value in (1.0, 5.0, 5.0, 1.0):
        gate.record_frame(value)
    assert gate.floor_ms(fallback=0.25) > 0.25


def test_qualified_copy_floor_prices_both_links_without_changing_link_terms():
    import copy
    from probeep_runtime.frame_observations import QualifiedFrameCosts
    from probeep_runtime.musa_experts import MusaExpertRuntime

    profile = dict(ms_per_route=.001, control_ms=.4, min_gain_ms=.4880269986154805,
                   route_ms=.00001, transfer_ms=1.015, transfer_ms_local=.4, horizon=4)
    original = copy.deepcopy(profile)
    floors = []
    for plane in ("intra", "cross"):
        runtime = MusaExpertRuntime.__new__(MusaExpertRuntime)
        runtime.normal_admission = profile
        runtime._normal_frame_context = (plane, "same_copy_geometry")
        runtime._normal_frame_costs = QualifiedFrameCosts()
        for elapsed in [.2, 16.] * 4:
            assert runtime._normal_frame_costs.observe_copy(
                (runtime._normal_frame_context, plane), 25171968, elapsed)
        priced = runtime._normal_admission_costs()
        assert priced["transfer_ms"] == original["transfer_ms"]
        assert priced["transfer_ms_local"] == original["transfer_ms_local"]
        assert priced["min_gain_ms"] >= original["min_gain_ms"]
        floors.append(priced["min_gain_ms"])
    assert floors == [15.8, 15.8]
    assert profile == original




def test_cross_rows_are_priced_by_the_same_selector() -> None:
    """One gate, two links: the cross plane must price through
    `admit_normal_replicas` (cross_only) instead of bypassing it, and the call
    must not touch the cache."""
    migration = pathlib.Path(__file__).with_name("expert_migration.py").read_text()
    gate = migration[migration.index("def admit_normal_replicas"):]
    gate = gate[:gate.index("\ndef ")]
    assert "cross_only=False" in gate and "apply=True" in gate
    # intra-node pairs are excluded before pricing
    assert "ranks_per_server_gate" in gate
    # pure price: no cache transaction on the read-only path
    assert "if not apply:" in gate
    assert "admitted_pairs=sorted(" in gate

    source = _cross_experts_source()
    assert "def _normal_cross_admit" in source
    admit = source[source.index("def _normal_cross_admit"):]
    admit = admit[:admit.index("\n    def ")]
    # `cross_only=False` is the co-existence contract: in cross-server mode the
    # intra-node admission in `sync_weights` is skipped, so pricing only the
    # remote rows left every same-server replica unpriced and therefore unrouted
    # while its bytes still shipped.  One selector must price both links.
    assert "cross_only=False, apply=False" in admit
    assert "SGLANG_CROSS_SERVER_ADMIT" in admit


def test_unified_selector_prices_intra_and_cross_rows_by_their_own_link() -> None:
    """In cross-server mode `sync_weights` skips the intra admission path, so
    `cross_only=False` must price both same-server and cross-server candidates
    in one pass while charging each link its own transfer cost."""
    from probeep_runtime.expert_migration import admit_normal_replicas
    from probeep_runtime.replica_cache import ReplicaCache

    cache = ReplicaCache(4, 1, 1)
    requested = [[-1], [0], [0], [-1]]
    assigned = [[0, 0], [0, 128], [0, 128], [0, 0]]
    expert_counts = [512, 0, 0, 0]
    base_costs = dict(
        ms_per_route=0.01,
        transfer_ms=0.1,
        transfer_ms_local=0.05,
        min_gain_ms=0.0,
        control_ms=0.1,
        route_ms=0.0,
        ranks_per_node=2,
    )

    _, cross_only_res = admit_normal_replicas(
        cache, requested, assigned, expert_counts, 0, base_costs,
        cross_only=True, apply=False)
    assert cross_only_res["admitted_pairs"] == [(2, 0)]

    _, unified_res = admit_normal_replicas(
        cache, requested, assigned, expert_counts, 0, base_costs,
        cross_only=False, apply=False)
    assert unified_res["admitted_pairs"] == [(1, 0), (2, 0)]

    expensive_intra = dict(base_costs, transfer_ms_local=10.0)
    assert admit_normal_replicas(
        cache, requested, assigned, expert_counts, 0, expensive_intra,
        cross_only=False, apply=False)[1]["admitted_pairs"] == [(2, 0)]

    expensive_cross = dict(base_costs, transfer_ms=10.0)
    assert admit_normal_replicas(
        cache, requested, assigned, expert_counts, 0, expensive_cross,
        cross_only=False, apply=False)[1]["admitted_pairs"] == [(1, 0)]


def test_python_cross_plan_routes_admitted_intra_and_cross_slots() -> None:
    """`_plan_impl` must not discard same-server replica slots when building
    `choice_table_rows`, and must record `admitted_intra` / `admitted_cross`."""
    from probeep_runtime.expert_migration import choice_table_rows

    source = _cross_experts_source()
    plan = source[source.index("def _plan_impl("):]
    plan = plan[:plan.index("\n    def ")]
    assert "owner_server != server:\n                                continue" not in plan
    assert "self._normal_cross_has_choices = bool(pairs)" in plan
    assert "self._normal_cross_plan_split = dict(" in plan

    # Expert 0 owned by rank 0 (server 0) replicated on rank 1 (intra, slot 0,
    # physical slot 1*2+1=3) and rank 2 (cross, slot 0, physical slot 2*2+1=5):
    # both appear in the choice row alongside home (physical slot 0).
    flat, max_choices = choice_table_rows(
        experts=4, home=1, slots=2, world=4, pairs=[(1, 0, 0), (2, 0, 0)])
    assert max_choices == 3
    assert flat[:3] == [0, 3, 5]



def test_a_priced_out_cross_slot_is_neither_routed_nor_published() -> None:
    source = _cross_experts_source()
    # The public `plan()` is a thin timer; the body lives in `_plan_impl`.
    plan = source[source.index("def _plan_impl("):]
    plan = plan[:plan.index("\n    def ")]
    assert "_normal_cross_admit(requested)" in plan
    assert "admitted_now = self._normal_cross_admitted" in plan
    route = plan[plan.index("if admitted_now is not None"):]
    route = route[:route.index("continue") + len("continue")]
    assert "not in admitted_now" in route
    # And the table itself is one upload now, not one per expert.
    table = plan[plan.index("flat, max_choices = choice_table_rows("):]
    table = table[:table.index("self._normal_cross_route_choices = choice_table")]
    assert "torch.tensor(" in table
    assert "choice_table[expert, :len(row)] = torch.tensor(" not in table
    # The posted set and its version reset have one owner; the todo reads it,
    # so both bodies are one region for these assertions.
    todo = source[source.index("def _cross_publish_bookkeeping"):]
    todo = todo[:todo.index("def _cross_server_pair_timeout_seconds")]
    assert "if (int(item[0]), int(item[2])) in admitted" in todo


def test_cross_demand_comes_from_the_all_gathered_counts() -> None:
    source = _cross_experts_source()
    block = source[source.index("def _normal_cross_assigned"):]
    block = block[:block.index("\n    def ")]
    assert "self.counts.cpu().tolist()" in block
    assert "assigned[destination][slot] = int(count)" in block


def _profile(**over):
    base = {
        "schema": 2, "scope": "measured_musa_normal_fp8", "evidence": {"n": 1},
        "shape": {"world": 16},
        "costs": {"control_ms": 0.75, "transfer_ms": 1.0, "ms_per_route": 2e-4,
                  "route_ms": 9e-6, "min_gain_ms": 0.0},
    }
    base.update(over)
    return base


def test_a_matching_shape_can_seed_a_price_from_another_pull_path() -> None:
    from probeep_runtime import normal_admission
    seeded = normal_admission.seeded_costs(
        _profile(), shape_diff={}, pull_diff=None, expected_schema=1,
        accepted_scopes=("measured_musa_normal_fp8",), allow_pull_mismatch=True)
    assert seeded is not None
    assert seeded["control_ms"] == 0.75 and seeded["transfer_ms"] == 1.0
    # The seed must say what it is, or a cell cannot tell it from a match.
    assert seeded["seeded"]["schema"] == {"expected": 1, "measured": 2}


def test_a_seed_is_refused_when_the_shape_or_the_opt_in_disagree() -> None:
    from probeep_runtime import normal_admission
    common = dict(pull_diff=None, expected_schema=1,
                  accepted_scopes=("measured_musa_normal_fp8",),
                  allow_pull_mismatch=True)
    # A different shape is not a prior, it is a different machine.
    assert normal_admission.seeded_costs(
        _profile(), shape_diff={"slots": {"expected": 32, "measured": 17}}, **common) is None
    # Wrong scope or no evidence: never seed.
    assert normal_admission.seeded_costs(_profile(scope="other"), shape_diff={}, **common) is None
    assert normal_admission.seeded_costs(_profile(evidence=None), shape_diff={}, **common) is None
    # And the opt-in is required.
    assert normal_admission.seeded_costs(
        _profile(), shape_diff={}, pull_diff=None, expected_schema=1,
        accepted_scopes=("measured_musa_normal_fp8",),
        allow_pull_mismatch=False) is None


def test_the_served_path_seeds_by_default_and_says_so() -> None:
    source = pathlib.Path(__file__).with_name("sglang_prefill.py").read_text()
    assert "allow_pull_mismatch=False" in source
    call = source[source.index("normal_admission_costs(\n                                admission_profile"):]
    call = call[:call.index(")") + 1]
    assert "PROBEEP_ADMISSION_PROFILE_SEED" in call and '"1"' in call
    assert "SGLANG_NORMAL_ADMISSION seeded" in source
    assert "normal_admission.seeded_costs(" in source


def test_cross_pricing_hands_the_selector_an_owner_load_vector() -> None:
    """`expert_counts` is one entry per expert; the per-destination matrix is a
    different object and made the selector reject the first priced layer."""
    source = _cross_experts_source()
    admit = source[source.index("def _normal_cross_admit"):]
    admit = admit[:admit.index("\n    def ")]
    assert "owner_counts = [" in admit
    assert "sum(int(row[expert]) for row in demand)" in admit
    assert "self.counts.sum(0).cpu().tolist()" not in admit
    call = admit[admit.index("admit_normal_replicas("):]
    assert "owner_counts" in call[:call.index("_normal_admission_costs()")]
    assert "assigned, self.counts," not in admit


def test_cross_pricing_reuses_one_counts_snapshot() -> None:
    """Assignment and owner pricing must share one host snapshot per layer."""
    source = _cross_experts_source()
    admit = source[source.index("def _normal_cross_admit"):]
    admit = admit[:admit.index("\n    def ")]
    assert admit.count("demand = self.counts.cpu().tolist()") == 1
    assert "_normal_cross_assigned(requested, demand)" in admit


def test_priced_cross_is_opt_in_and_the_publish_filter_is_a_second_opt_in() -> None:
    """A priced cross run aborted the EP group (r169) while unpriced runs were
    clean, so the price is off by default and the collective-side filter is a
    separate switch from the pricing itself."""
    source = _cross_experts_source()
    # The public `plan()` is a thin timer; the body lives in `_plan_impl`.
    plan = source[source.index("def _plan_impl("):]
    plan = plan[:plan.index("\n    def ")]
    assert 'os.environ.get("PROBEEP_CROSS_SERVER_PRICE", "0") == "1"' in plan
    # The posted set and its version reset have one owner; the todo reads it,
    # so both bodies are one region for these assertions.
    todo = source[source.index("def _cross_publish_bookkeeping"):]
    todo = todo[:todo.index("def _cross_server_pair_timeout_seconds")]
    assert 'PROBEEP_CROSS_SERVER_PRICE_PUBLISH", "0"' in todo
    # Filtering the publish list short-circuits to the unfiltered list when off.
    assert todo.index("PROBEEP_CROSS_SERVER_PRICE_PUBLISH") < todo.index(
        "if (int(item[0]), int(item[2])) in admitted")




def test_choice_table_is_one_flat_upload_with_the_owner_first() -> None:
    """The table used to be built by 256 per-expert tensor assignments inside a
    layer; it is a pure function of the placement, so it must be one upload."""
    from probeep_runtime.expert_migration import choice_table_rows
    home, slots, world = 4, 8, 4
    experts = world * home
    pairs = [(2, 0, 5), (1, 1, 5), (3, 2, 6)]
    flat, width = choice_table_rows(experts, home, slots, world, pairs)
    assert width == 3
    assert len(flat) == experts * width
    row5 = flat[5 * width:(5 + 1) * width]
    # Owner slot first, then the replicas in the order the caller supplied.
    assert row5[0] == (5 // home) * slots + (5 % home)
    assert row5[1] == 2 * slots + home + 0
    assert row5[2] == 1 * slots + home + 1
    # An expert with no replica keeps a single choice and is padded with -1.
    row0 = flat[0:width]
    assert row0[0] == (0 // home) * slots + 0 and row0[1:] == [-1, -1]
    assert flat[6 * width] == (6 // home) * slots + (6 % home)


def test_choice_table_ignores_slots_and_experts_that_do_not_exist() -> None:
    from probeep_runtime.expert_migration import choice_table_rows
    home, slots, world = 4, 8, 4
    # slot beyond the replica range, expert out of range, negative expert
    flat, width = choice_table_rows(world * home, home, slots, world,
                                    [(0, 99, 5), (0, 0, 999), (0, 0, -1)])
    assert width == 1
    assert all(value >= 0 for value in flat)


def test_plan_entry_is_timed_but_only_when_asked() -> None:
    """The plan timer must wrap the entry, not one branch: the layout fast path
    returns early, so an instrument inside the cross block reports nothing on the
    cells that take it (addendum 146)."""
    source = _cross_experts_source()
    head = source[source.index("    def plan(self, plan_key=None"):
                 source.index("    def _plan_impl(")]
    assert 'os.environ.get("PROBEEP_PLAN_TIMING", "0") != "1"' in head
    # Off: one delegation, no timing at all.
    disabled = head[head.index('!= "1"'):head.index("started = time.perf_counter()")]
    assert "return self._plan_impl(" in disabled
    assert "_normal_plan_timing" not in disabled
    # On: the call is wrapped and the line is printed from a finally.
    enabled = head[head.index("started = time.perf_counter()"):]
    assert "try:" in enabled and "finally:" in enabled
    assert "plan_total_ms=" in enabled
    assert enabled.index("return self._plan_impl(") < enabled.index("_normal_plan_timing(")
    impl = source[source.index("    def _plan_impl("):
                  source.index("    def _plan_impl(") + 400]
    assert "native_only=False" in impl and "shared_plan=None" in impl


def test_a_cached_layout_skips_the_counts_collective() -> None:
    """One 16-rank all-gather per layer is on the critical path; when the gate's
    own signature says the layout is unchanged, the gathered counts would equal
    `self.counts`, so the plan must not launch the collective (addendum 147)."""
    source = _cross_experts_source()
    order = source[source.index('trace_stage("histogram_ready")'):]
    order = order[:order.index('trace_stage("counts_ready")')]
    # The decision is taken before the gather...
    assert order.index("skip_counts_gather") < order.index("all_gather_into_tensor")
    # ...and it only fires when the gate published a matching key.
    decision = order[:order.index("Replica IPC/cache")]
    assert "_normal_gate_counts_key" in decision
    # ...compared against the signature of the counts this plan last gathered.
    assert "_normal_plan_sign" in decision
    # ...and it is opt-in: a per-rank signature is not a cross-rank agreement,
    # and skipping a collective on it hung the live cell (addendum 148).
    assert 'PROBEEP_PLAN_SKIP_COUNTS_GATHER", "0") == "1"' in decision
    assert "_normal_layout_cache_valid" in decision
    # The skip path must consume the gate's staged histogram, or the next layer
    # would reuse a stale one.
    skip = source[source.index("if skip_counts_gather:"):]
    skip = skip[:skip.index("if histogram is not None:\n                counters")]
    assert "self._normal_gate_histogram = None" in skip
    assert "self._normal_gate_planner_topk = None" in skip
    assert "counts_gather_skipped" in skip
    # A gathered layer records its signature so the next identical one can skip.
    remember = source[source.index("if not skip_counts_gather:"):]
    remember = remember[:remember.index('trace_stage("counts_ready")')]
    assert "self._normal_plan_sign = counts_key_early" in remember
    # The gate must publish a real signature, not the permanently-None key it
    # used to write here.
    gate = source[source.index("self._normal_gate_counts_key = ("):]
    gate = gate[:gate.index("\n        )") + len("\n        )")]
    assert "tokens_per_rank" in gate and "hot_share" in gate


def test_each_plan_emits_its_own_segment_breakdown() -> None:
    """`plan_total_ms` says how long the step is, not where it goes.  The marks
    are taken at the stages the slow path already names (input, histogram ready,
    counts ready, plan ready) and printed as per-segment milliseconds."""
    source = _cross_experts_source()
    stage = source[source.index("            def trace_stage(stage):"):]
    stage = stage[:stage.index('trace_stage("input")')]
    assert "self._plan_marks.append((time.perf_counter(), stage))" in stage
    wrapper = source[source.index("        started = time.perf_counter()"):
                     source.index("    def _plan_impl(")]
    assert "self._plan_marks = []" in wrapper
    assert "segments[name] = round(" in wrapper
    assert 'segments["tail"]' in wrapper
    assert "segments=segments," in wrapper
    # The list must not outlive the call, or the next plan reuses stale marks.
    assert "self._plan_marks = None" in wrapper
    init = source[source.index("        self._normal_cross_admitted = None"):]
    assert "self._plan_marks = None" in init[:400]


def test_the_plan_timing_line_carries_the_segment_dict() -> None:
    """`segments` is a dict, not a scalar: coercing every field with float()
    crashed the scheduler on the first plan of the cell (TypeError: float()
    argument must be a string or a real number, not 'dict')."""
    source = _cross_experts_source()
    body = source[source.index("    def _normal_plan_timing(self, **fields):"):]
    body = body[:body.index("    def _normal_stage_timing(")]
    assert "isinstance(value, dict)" in body
    assert 'payload[key] = {name: round(float(millis), 3)' in body
    assert "**payload" in body
    assert "float(value), 3) for key, value in fields.items()" not in body


def test_cache_reuse_compares_placement_counts_even_when_gate_signatures_match():
    import ast
    from types import SimpleNamespace
    import torch

    path = pathlib.Path(__file__).with_name("musa_experts.py")
    cls = next(node for node in ast.parse(path.read_text()).body
               if isinstance(node, ast.ClassDef) and node.name == "MusaExpertRuntime")
    plan = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                and node.name == "_plan_impl")
    nodes = next(body for node in ast.walk(plan) if isinstance(node, ast.If)
                 for body in (node.body, node.orelse)
                 if any(isinstance(child, ast.Assign)
                         and ast.unparse(child.targets[0]) == "cached_counts"
                         for child in body))
    start = next(i for i, node in enumerate(nodes)
                 if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "cached_counts")
    stop = next(i for i, node in enumerate(nodes)
                if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "self._normal_plan_cache_hit")
    code = compile(ast.Module(body=nodes[start:stop + 1], type_ignores=[]), str(path), "exec")
    before = torch.zeros((16, 256), dtype=torch.int32)
    before[:, 0] = 227
    changed = torch.zeros_like(before)
    changed[:, 4] = 227
    state = SimpleNamespace(_normal_layout_cache_valid=True, _normal_counts_host=None,
        _normal_layout_cache_counts=before.clone(), counts=changed,
        _normal_gate_counts_tensor=changed.clone(),
        _normal_gate_counts_key=(227, 32., 227, True),
        _normal_plan_sign=(227, 32., 227, True))
    local_dist = SimpleNamespace(is_available=lambda: False)
    exec(code, dict(self=state, torch=torch, dist=local_dist))
    assert state._normal_plan_cache_hit is False
    state.counts = before.clone()
    exec(code, dict(self=state, torch=torch, dist=local_dist))
    assert state._normal_plan_cache_hit is True


def test_the_layer_times_its_input_staging_before_the_executor() -> None:
    """The executor call is the same `native_forward` both arms use, so the
    remaining gap against DeepEP must be in what the layer does before it; that
    work was not on any stage counter until now (addendum 152)."""
    source = _cross_experts_source()
    assert '"input_stage": 0.0' in source
    entry = source[source.index("            stage_started = time.perf_counter()"):]
    entry = entry[:entry.index('"input_stage", stage_started')]
    assert "self.stage(activations, indices, gates" in entry
    # Timed before the gate/executor branches, so it cannot be attributed to them.
    assert entry.index("stage_started") < entry.index("self.stage(")


def test_the_synchronous_cross_publish_is_on_the_stage_counters() -> None:
    """The publish is the cost that turns the intra-node +14% into the cross-rack
    -11%, and it happens inside the layer, so it has to be on the same stage
    counters as gate/planner/dispatch - not only in the gate's own pricing."""
    source = _cross_experts_source()
    assert '"publish": 0.0' in source
    publish = source[source.index("def _publish_cross_server_pairs"):]
    sync = publish[publish.index("if os.environ.get(\"PROBEEP_CROSS_SERVER_ASYNC\", \"0\") != \"1\":"):]
    sync = sync[:sync.index("return copied")]
    assert 'self.transfer_weight_batch(' in sync
    assert '"publish", frame_started' in sync
    # Timed around the transfer itself, in a finally, so a failing batch is billed.
    assert "try:" in sync and "finally:" in sync
    assert sync.index("try:") < sync.index("transfer_weight_batch(") < sync.index('"publish", frame_started')


def test_the_cross_namespace_is_only_used_when_a_pair_was_admitted() -> None:
    """Turning cross-rack publishing on with zero admitted pairs still switched
    every layer to the slot namespace, which made the executor carry `slots`
    experts per rank instead of `home` - the whole difference between the -11%
    and the +14% cell (addendum 154)."""
    import torch
    from probeep_runtime.musa_experts import MusaExpertRuntime

    runtime = MusaExpertRuntime.__new__(MusaExpertRuntime)
    runtime._normal_cross_server_active = True
    runtime._normal_cross_admitted = {(0, 2)}
    runtime._normal_cross_has_choices = False
    runtime.home, runtime.slots = 2, 3
    runtime.selected = torch.tensor([[2, -1]], dtype=torch.int64)
    runtime.routed = torch.tensor([[2, -1]], dtype=torch.int64)
    runtime.normal_route_ns = dict(owner=0, slots=0, cached=0, map=0)
    # Admission alone is not publication: slot2 must not be consumed yet.
    torch.testing.assert_close(runtime._normal_route_ids_impl(),
                               torch.tensor([[3, -1]], dtype=torch.int64))
    assert runtime.normal_route_ns["owner"] == 1
    # The published table has already applied admission and readiness masks.
    runtime._normal_cross_has_choices = True
    assert runtime._normal_route_ids_impl() is runtime.routed
    assert runtime.normal_route_ns["slots"] == 1
    runtime._normal_cross_admitted = set()
    runtime._normal_cross_has_choices = False
    torch.testing.assert_close(runtime._normal_route_ids_impl(),
                               torch.tensor([[3, -1]], dtype=torch.int64))


def test_the_whole_forward_is_timed_so_the_stage_sum_can_be_checked() -> None:
    """The stage counters only see what happens between their own marks; a cell
    whose layer is 3 ms slower than another with the same stage numbers needs the
    whole-forward wall time to show it (addendum 156)."""
    source = _cross_experts_source()
    wrapper = source[source.index("    def forward(self, *args, **kwargs):"):]
    wrapper = wrapper[:wrapper.index("    def _forward_impl(")]
    # The env names moved behind the shared resolvers when the scheduler turned
    # out to inherit only PROBEEP_NORMAL_* (addendum 163); the wrapper still has
    # to consult them on every call.
    assert "diagnostic_wall_timing()" in wrapper
    assert "diagnostic_samples_path()" in wrapper
    assert "return self._forward_impl(*args, **kwargs)" in wrapper
    assert "normal_layer_wall_ms +=" in wrapper
    assert "normal_layer_wall_calls += 1" in wrapper
    # Both counters are published on the audit line.
    assert '"normal_layer_wall_ms": round(self.normal_layer_wall_ms, 3)' in source
    assert '"normal_layer_wall_calls": self.normal_layer_wall_calls' in source


def test_the_plan_line_carries_the_forward_wall_time() -> None:
    """Cross-OFF cells print no audit line, so the only surface both cells share
    is the plan timing line; it has to carry the whole-forward wall time and reset
    per line, otherwise the two configurations cannot be compared at all
    (addendum 157)."""
    source = _cross_experts_source()
    wrapper = source[source.index("            self._normal_plan_timing("):]
    wrapper = wrapper[:wrapper.index("    def _plan_impl(")]
    assert "wall_ms=round(" in wrapper
    assert "wall_n=getattr(" in wrapper
    assert "self._normal_wall_since_print_ms = 0.0" in wrapper
    assert "self._normal_wall_since_print_n = 0" in wrapper
    forward = source[source.index("    def forward(self, *args, **kwargs):"):]
    forward = forward[:forward.index("    def _forward_impl(")]
    assert "_normal_wall_since_print_ms" in forward
    assert "_normal_wall_since_print_n" in forward


def test_the_gap_before_the_executor_is_timed_on_the_hot_path() -> None:
    """The hot path is 3.1 ms per layer while its gate (0.17) and planner (0.19)
    cannot explain it, so the region between input staging and the executor call
    has to be on a counter (addendum 159).  It must sit inside the same block as
    the dispatch timer, not outside a try, or the numbers are meaningless."""
    source = _cross_experts_source()
    assert '"pre_dispatch": 0.0' in source
    marks = source.count('"pre_dispatch", stage_started')
    assert marks >= 4
    hot = source[source.index('self.last_execution_mode = "official_normal_counts_gate"'):]
    hot = hot[:hot.index('return output, 0')]
    assert '"pre_dispatch", stage_started' in hot
    assert hot.index('"pre_dispatch"') < hot.index("dispatch_started")


def test_the_stock_executor_is_the_only_engine_for_an_fp8_hot_layer() -> None:
    """ProbeEP's own engine is bf16-chunked: handing it an FP8 hot layer crashed
    the device twice (init abort, then `scale_b must be contiguous` inside the FP8
    GEMM), so the hot FP8 layer must keep going through the stock executor
    (addendum 161).  The takeover branch is gone, not merely disabled."""
    source = _cross_experts_source()
    assert "probeep_counts_gate_compute" not in source
    assert 'PROBEEP_NORMAL_COUNTS_GATE_COMPUTE' not in source
    hot = source[source.index('self.last_execution_mode = "official_normal_counts_gate"'):]
    hot = hot[:hot.index("return output, 0")]
    assert "native_forward(" in hot
    assert "self.compute()" not in hot


def test_the_plan_line_carries_the_forward_wall_time() -> None:
    """Cross-OFF cells print no audit line, so the only surface both cells share
    is the plan timing line; it has to carry the whole-forward wall time and reset
    per line, otherwise the two configurations cannot be compared at all
    (addendum 157)."""
    source = _cross_experts_source()
    wrapper = source[source.index("            self._normal_plan_timing("):]
    wrapper = wrapper[:wrapper.index("    def _plan_impl(")]
    assert "wall_ms=round(" in wrapper
    assert "wall_n=getattr(" in wrapper
    assert "self._normal_wall_since_print_ms = 0.0" in wrapper
    assert "self._normal_wall_since_print_n = 0" in wrapper
    forward = source[source.index("    def forward(self, *args, **kwargs):"):]
    forward = forward[:forward.index("    def _forward_impl(")]
    assert "_normal_wall_since_print_ms" in forward
    assert "_normal_wall_since_print_n" in forward


def test_the_gap_before_the_executor_is_timed_on_the_hot_path() -> None:
    """The hot path is 3.1 ms per layer while its gate (0.17) and planner (0.19)
    cannot explain it, so the region between input staging and the executor call
    has to be on a counter (addendum 159).  It must sit inside the same block as
    the dispatch timer, not outside a try, or the numbers are meaningless."""
    source = _cross_experts_source()
    assert '"pre_dispatch": 0.0' in source
    marks = source.count('"pre_dispatch", stage_started')
    assert marks >= 4
    hot = source[source.index('self.last_execution_mode = "official_normal_counts_gate"'):]
    hot = hot[:hot.index('return output, 0')]
    assert '"pre_dispatch", stage_started' in hot
    assert hot.index('"pre_dispatch"') < hot.index("dispatch_started")


def test_the_stock_executor_is_the_only_engine_for_an_fp8_hot_layer() -> None:
    """ProbeEP's own engine is bf16-chunked: handing it an FP8 hot layer crashed
    the device twice - an init abort, then `scale_b must be contiguous` inside the
    FP8 GEMM - so the hot FP8 layer keeps going through the stock executor
    (addendum 161).  The takeover branch is gone, not merely disabled."""
    source = _cross_experts_source()
    assert "probeep_counts_gate_compute" not in source
    assert "PROBEEP_NORMAL_COUNTS_GATE_COMPUTE" not in source
    hot = source[source.index('self.last_execution_mode = "official_normal_counts_gate"'):]
    hot = hot[:hot.index("return output, 0")]
    assert "native_forward(" in hot
    assert "self.compute()" not in hot


def test_the_served_adapter_carries_the_layer_sampler() -> None:
    """The served copies are the patched module attributes, so a sampler only on
    DeepEPMoE.forward_impl captured nothing while the cheap gate printed every
    layer (addendum 163)."""
    path = pathlib.Path(__file__).with_name("sglang_prefill.py")
    source = path.read_text()
    adapter = source[source.index("    _adapter_body = forward"):]
    adapter = adapter[:adapter.index("    forward = install_pass_profiler(forward)")]
    assert "wall_sampler.add(record)" in adapter
    assert 'hotpath_counters()["normal_stage_timings_ms"]' in adapter
    assert 'record["rank"] = getattr(runtime_after, "rank", -1)' in adapter


def test_the_runtime_cache_is_not_used_as_a_call_counter() -> None:
    """`states` caches one runtime per layer; using it to count audit calls
    replaced the runtime with an int, so every later reader saw the int
    (addendum 163: the layer sampler lost rank and stage deltas)."""
    path = pathlib.Path(__file__).with_name("sglang_prefill.py")
    source = path.read_text()
    assert "states[layer] = states.get(layer, 0) + 1" not in source
    assert "_route_audit_calls" in source
    assert "states[layer] = runtime" in source


def test_method2_device_cross_replica_placement_matches_python_reference() -> None:
    """Method 2 (`plan_cross_replicas_device`) must match `plan_cross_replicas`
    bit-for-bit across ties, existing local/remote slots, and pair caps."""
    import torch
    from probeep_runtime.expert_migration import (
        cross_slot_count, plan_cross_replicas, plan_cross_replicas_device)

    home, world, replica_slots, rps = 4, 4, 4, 2
    experts = home * world
    # Row 0 already holds expert 9 in slot 0; row 1 has slot 1 occupied by local expert 2
    rows = [
        [9, -1, -1, -1],
        [-1, 2, -1, -1],
        [-1, -1, -1, -1],
        [1, -1, 5, -1],
    ]
    counts = [
        [0, 10, 0, 5, 20, 0, 0, 0, 50, 50, 30, 0, 15, 0, 0, 5],
        [5, 0, 12, 0, 10, 0, 0, 0, 20, 20, 40, 0, 15, 0, 0, 0],
        [0, 25, 0, 0, 10, 8, 0, 0, 10, 10, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 5, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ]
    for limit in (None, 0, 1, 3, 5, 20):
        expected = plan_cross_replicas(rows, counts, home, replica_slots, rps, limit)
        rows_t = torch.tensor(rows, dtype=torch.int32)
        counts_t = torch.tensor(counts, dtype=torch.int32)
        placed_t, cross_t = plan_cross_replicas_device(
            rows_t, counts_t, home, replica_slots, rps, limit)
        assert placed_t.tolist() == expected, f"mismatch at limit={limit}"
        assert int(cross_t.item()) == cross_slot_count(expected, home, rps)


def test_method2_device_choice_table_matches_python_reference() -> None:
    """Method 2 (`choice_table_device`) must match `choice_table_rows` bit-for-bit
    under readiness and admission masks."""
    import torch
    from probeep_runtime.expert_migration import (
        choice_table_device, choice_table_rows)

    home, slots, world, rps = 4, 8, 4, 2
    experts = world * home
    placed = [
        [8, 9, 12, -1],
        [9, 10, -1, -1],
        [1, 5, -1, -1],
        [1, 2, 5, -1],
    ]
    ready_slots = {(0, 4), (0, 5), (1, 4), (2, 4), (3, 4), (3, 6)}
    admitted = {(0, 9), (1, 9), (2, 1), (3, 1), (3, 5)}

    pairs = []
    for destination, row in enumerate(placed):
        server = destination // rps
        for rep_idx, exp in enumerate(row):
            if exp < 0 or (exp // home) // rps == server:
                continue
            if (destination, home + rep_idx) not in ready_slots:
                continue
            if (destination, exp) not in admitted:
                continue
            pairs.append((destination, rep_idx, exp))

    flat, width = choice_table_rows(experts, home, slots, world, pairs)
    expected_table = torch.tensor(flat, dtype=torch.int32).view(experts, width)

    ready_mask = torch.zeros((world, slots - home), dtype=torch.bool)
    for d, s in ready_slots:
        ready_mask[d, s - home] = True
    admitted_mask = torch.zeros((world, experts), dtype=torch.bool)
    for d, e in admitted:
        admitted_mask[d, e] = True

    table_t, counts_t = choice_table_device(
        torch.tensor(placed, dtype=torch.int32),
        home, slots, world, rps,
        ready_mask=ready_mask, admitted_mask=admitted_mask)
    assert table_t.tolist() == expected_table.tolist()
    assert counts_t.tolist() == (expected_table >= 0).sum(dim=1).tolist()


def test_method1_async_lag1_cross_planner_lifecycle() -> None:
    """Method 1 (`AsyncLag1CrossPlanner`) returns owner fallback on cold start,
    stages non-blocking copies, and commits the choice table once polled ready."""
    import torch
    from probeep_runtime.expert_migration import AsyncLag1CrossPlanner

    world, home, slots, rps = 4, 4, 6, 2
    planner = AsyncLag1CrossPlanner(world, home, slots, torch.device("cpu"))
    rows = torch.full((world, slots - home), -1, dtype=torch.int32)
    counts = torch.zeros((world, world * home), dtype=torch.int32)
    counts[:, 9] = 100  # hot expert 9 on server 1

    # Layer 0 cold start: poll sees nothing, enqueue stages copy, active_state
    # immediately returns owner-only table without blocking.
    assert planner.poll_and_commit(rps, 0, lambda d, s, **kw: True, None) is False
    assert planner.enqueue(counts, rows) is True
    placed0, table0, rcounts0, req0 = planner.active_state(rows)
    assert req0 == 0
    assert table0.shape == (world * home, 1)
    assert (rcounts0 == 1).all()

    # Layer 1: poll_and_commit commits the staged snapshot; active_state now
    # serves the cross-server replica choice table for expert 9.
    assert planner.poll_and_commit(rps, 0, lambda d, s, **kw: True, None) is True
    assert planner.generations == 1
    placed1, table1, rcounts1, req1 = planner.active_state(rows)
    assert req1 > 0
    # Expert 9 (on server 1) is replicated on server 0 (ranks 0 and 1, slot 4)
    assert int(rcounts1[9].item()) == 3
    assert table1[9].tolist() == [(9 // home) * slots + (9 % home), 0 * slots + 4, 1 * slots + 4]


def test_symmetric_latch_override_in_cross_server_collective_mode() -> None:
    """`PROBEEP_CROSS_SERVER_SYMMETRIC_LATCH=1` lets `cross_server_collective_mode()`
    permit rank-symmetric batch latch while explicit value checks remain unchanged."""
    import os as _os
    from probeep_runtime.expert_migration import cross_server_collective_mode

    old_mig = _os.environ.get("PROBEEP_CROSS_SERVER_MIGRATION")
    old_latch = _os.environ.get("PROBEEP_CROSS_SERVER_SYMMETRIC_LATCH")
    try:
        _os.environ["PROBEEP_CROSS_SERVER_MIGRATION"] = "1"
        _os.environ.pop("PROBEEP_CROSS_SERVER_SYMMETRIC_LATCH", None)
        assert cross_server_collective_mode() is True
        _os.environ["PROBEEP_CROSS_SERVER_SYMMETRIC_LATCH"] = "1"
        assert cross_server_collective_mode() is False
        assert cross_server_collective_mode("1") is True
    finally:
        if old_mig is None:
            _os.environ.pop("PROBEEP_CROSS_SERVER_MIGRATION", None)
        else:
            _os.environ["PROBEEP_CROSS_SERVER_MIGRATION"] = old_mig
        if old_latch is None:
            _os.environ.pop("PROBEEP_CROSS_SERVER_SYMMETRIC_LATCH", None)
        else:
            _os.environ["PROBEEP_CROSS_SERVER_SYMMETRIC_LATCH"] = old_latch



def test_method1_commit_publishes_the_placement_as_host_rows() -> None:
    """A lag-1 commit already materializes the placement on the host, so the
    layer's cache transaction must consume those rows instead of draining the
    stream to read the device table back."""
    import torch
    from probeep_runtime.expert_migration import AsyncLag1CrossPlanner

    world, home, slots, rps = 4, 4, 6, 2
    planner = AsyncLag1CrossPlanner(world, home, slots, torch.device("cpu"))
    rows = torch.full((world, slots - home), -1, dtype=torch.int32)
    counts = torch.zeros((world, world * home), dtype=torch.int32)
    counts[:, 9] = 100

    # No commit yet: there is no host placement to offer.
    assert planner.committed_placed_list is None
    planner.poll_and_commit(rps, 0, lambda d, s, **kw: True, None)
    planner.enqueue(counts, rows)
    planner.active_state(rows)
    assert planner.committed_placed_list is None

    assert planner.poll_and_commit(rps, 0, lambda d, s, **kw: True, None) is True
    placed, _table, _rcounts, _req = planner.active_state(rows)
    # The stored rows must be exactly the table the device copy was built from,
    # otherwise the cache would publish a placement the runtime does not run.
    assert planner.committed_placed_list == tuple(
        tuple(row) for row in placed.tolist())


def test_cross_publish_observes_replacements_after_the_cap_is_filled() -> None:
    """A full slot budget cannot hide another rank's replacement plan."""
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    entry = source.index("def _publish_cross_server_pairs")
    block = source[entry:source.index("def _cross_publish_payload_bytes")]
    gather = block.index("transfers = self._global_cross_transfers()")
    assert "len(self._cross_publish_bookkeeping()) >= pair_cap" not in block[:gather]
    assert "_cross_ready_slots" not in block[:gather]
    # One owner for the lazy init and the version reset, or a path that skips
    # the gather would leave a stale set behind and suppress every publish.
    assert "def _cross_publish_bookkeeping" in source
    todo = source[source.index("def _cross_publish_todo"):entry]
    assert "self._cross_publish_bookkeeping(weight_version=weight_version)" in todo
    for marker in ('hasattr(self, "_cross_ready_slots")',
                   'self._cross_ready_version = version'):
        assert marker not in todo, marker


def test_cross_plan_hands_its_host_rows_to_the_cache_transaction() -> None:
    """The planner of a cross-server layer owns the placement as host rows; the
    forward path must pass them on instead of letting `sync_weights` read the
    device table back (one stream drain per MoE layer)."""
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    assert "self._cross_plan_replicas_host = (\n" in source
    forward = source.index('sync_kwargs = dict(')
    block = source[forward:forward + 900]
    assert '"_cross_plan_replicas_host"' in block, block
    assert 'sync_kwargs["replicas_host"] = cross_host' in block, block
    # Only a cross-server layer has host rows to offer; other layouts keep the
    # existing readback so the cache still sees the placement it published.
    assert 'getattr(self, "_normal_cross_server_active", False)' in block, block


def test_cross_plan_switch_reloads_on_change_and_never_raises(tmp_path) -> None:
    """Live A/B needs a switch that reflects a file edit within one layer, costs
    no more than a stat, and degrades to the compiled default on a bad file."""
    import os as _os
    from probeep_runtime import expert_migration as _em

    path = tmp_path / "cross_plan_mode.txt"
    original = _em.CROSS_PLAN_SWITCH_PATH
    _em.CROSS_PLAN_SWITCH_PATH = str(path)
    _em._cross_plan_switch_cache.update(key=None, value={})
    try:
        # Missing file: empty switch, so every caller keeps its default.
        assert _em.cross_plan_switch() == {}

        path.write_text('{"cross_plan_mode": "device", "symmetric_latch": "1"}')
        assert _em.cross_plan_switch()["cross_plan_mode"] == "device"
        assert _em.cross_plan_switch()["symmetric_latch"] == "1"

        # A malformed switch is empty, never an exception inside a layer.
        path.write_text('{"cross_plan_mode": ')
        _os.utime(path, ns=(1, 1))
        assert _em.cross_plan_switch() == {}

        # Plain text still selects a mode.
        path.write_text("async_lag1\n")
        _os.utime(path, ns=(2, 2))
        assert _em.cross_plan_switch()["cross_plan_mode"] == "async_lag1"

        # Same stat identity: the cached value is reused, so no re-parse per
        # layer.  Re-reading is what the mtime key exists to avoid.
        cached = _em.cross_plan_switch()
        assert cached == {"cross_plan_mode": "async_lag1"}
        same = _os.stat(path)
        # Rewrite with an identical stat identity: same bytes-wide mode, same
        # timestamp, so the switch must serve the cached value.
        path.write_text("python    \n")
        _os.utime(path, ns=(same.st_atime_ns, same.st_mtime_ns))
        assert _os.stat(path).st_size == same.st_size
        assert _em.cross_plan_switch() == cached

        # And the latch reaches the collective-mode gate.
        _em._cross_plan_switch_cache.update(key=None, value={})
        path.write_text('{"symmetric_latch": "1"}')
        _os.utime(path, ns=(3, 3))
        old_mig = _os.environ.get("PROBEEP_CROSS_SERVER_MIGRATION")
        old_latch = _os.environ.get("PROBEEP_CROSS_SERVER_SYMMETRIC_LATCH")
        try:
            _os.environ["PROBEEP_CROSS_SERVER_MIGRATION"] = "1"
            _os.environ.pop("PROBEEP_CROSS_SERVER_SYMMETRIC_LATCH", None)
            assert _em.cross_server_collective_mode() is False
        finally:
            for name, old in (("PROBEEP_CROSS_SERVER_MIGRATION", old_mig),
                              ("PROBEEP_CROSS_SERVER_SYMMETRIC_LATCH", old_latch)):
                if old is None:
                    _os.environ.pop(name, None)
                else:
                    _os.environ[name] = old
    finally:
        _em.CROSS_PLAN_SWITCH_PATH = original
        _em._cross_plan_switch_cache.update(key=None, value={})


def test_plan_timing_can_be_armed_from_the_live_switch() -> None:
    """The scheduler never sees the launcher env, so a per-cell planner A/B needs
    the plan's own milliseconds on the same switch the mode reads - otherwise the
    only evidence is TTFT, which cannot tell "cheaper" from "hidden"."""
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    entry = source.index("def _normal_plan_timing")
    block = source[entry:entry + 2400]
    assert 'os.environ.get("PROBEEP_PLAN_TIMING", "0") != "1"' in block
    assert 'cross_plan_switch().get("plan_timing")' in block
    # The readback count is what separates "cheaper" from "moved", and the mode
    # names the arm the line belongs to.
    assert "replica_gpu_to_host_reads" in block
    assert "mode=self._cross_server_plan_mode()" in block


def test_cross_server_migration_switch_prefers_the_file(tmp_path) -> None:
    """The scheduler's environment filter drops `PROBEEP_CROSS_SERVER_MIGRATION`,
    so a run that trusted it measured the official path while labelled
    cross-server.  The switch file is the channel that does arrive."""
    import os as _os
    from probeep_runtime import expert_migration as _em

    path = tmp_path / "cross_plan_mode.txt"
    original = _em.CROSS_PLAN_SWITCH_PATH
    _em.CROSS_PLAN_SWITCH_PATH = str(path)
    _em._cross_plan_switch_cache.update(key=None, value={})
    old = _os.environ.get("PROBEEP_CROSS_SERVER_MIGRATION")
    try:
        _os.environ["PROBEEP_CROSS_SERVER_MIGRATION"] = "1"
        # No file: the env is the launch-time fallback.
        assert _em.cross_server_migration_switch() == "1"

        path.write_text('{"migration": "0"}')
        assert _em.cross_server_migration_switch() == "0"
        path.write_text('{"migration": "on"}')
        assert _em.cross_server_migration_switch() == "1"

        # And the enable predicate it feeds stays a pure function of its inputs.
        assert _em.cross_server_enabled("fp8", True, "1") is True
        assert _em.cross_server_enabled("fp8", True, "0") is False
        assert _em.cross_server_enabled("bf16", True, "1") is False
        assert _em.cross_server_enabled("fp8", False, "1") is False
    finally:
        _em.CROSS_PLAN_SWITCH_PATH = original
        _em._cross_plan_switch_cache.update(key=None, value={})
        if old is None:
            _os.environ.pop("PROBEEP_CROSS_SERVER_MIGRATION", None)
        else:
            _os.environ["PROBEEP_CROSS_SERVER_MIGRATION"] = old


def test_the_cross_arm_is_read_per_layer_and_narrows_the_capability() -> None:
    """Banks are sized once, so the per-layer gate may only narrow: every
    cost-bearing site asks it, while the safety fallbacks keep the capability
    flag and still rewrite stale cross slots after the arm is turned off."""
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    gate = source[source.index("def _cross_server_enabled_now"):
                  source.index("def _cross_server_plan_mode")]
    assert 'getattr(self, "normal_cross_server_enabled", False)' in gate
    assert 'cross_server_migration_switch() == "1"' in gate

    # Construction uses the switch-aware value, not the filtered env name.
    build = source[source.index("self.normal_cross_server_enabled = "):]
    build = build[:build.index(")",
                               build.index("cross_server_enabled(")) + 1]
    assert "cross_server_migration_switch()" in build
    assert 'os.environ.get("PROBEEP_CROSS_SERVER_MIGRATION"' not in build

    # Placement, derivation, pricing and both publish gates agree per layer.
    assert "self.uses_cross_server_now()" in source
    assert source.count("self.uses_cross_server_now()") >= 5
    # The route-map fallback and the missing-plane warning stay on capability,
    # or turning the arm off would leave a stale cross slot routed.
    route_at = source.index("self.cache.resolve_ready_routes(")
    route = source[route_at - 700:route_at]
    assert 'getattr(self, "normal_cross_server_enabled", False)' in route


def test_the_capability_is_reported_once_without_the_trace_switch() -> None:
    """The env-gated flag line cannot answer "is the cross path armed" on a
    launch that passes TRACE=0, which is how three cells measured the official
    path while being labelled cross-server."""
    import pathlib as _pathlib

    source = (_pathlib.Path(__file__).resolve().parent / "musa_experts.py").read_text()
    assert "_capability_reported = False" in source
    at = source.index("SGLANG_CROSS_SERVER_CAPABILITY")
    block = source[at - 900:at + 400]
    assert "if not MusaExpertRuntime._capability_reported" in block
    assert "switch=cross_server_migration_switch()" in block
    assert "trace_env=" in block


def test_runtime_env_switch_restores_the_names_the_scheduler_lost(tmp_path) -> None:
    """Measured: the scheduler's environ carries 29 of the launcher's 103
    PROBEEP_* names and drops `PROBEEP_NORMAL_ADMISSION_PROFILE`, which decides
    whether the prefill builds a runtime with a planner at all.  The overlay is
    the only surface that survives that filter."""
    import json as _json
    import os as _os

    from probeep_runtime import apply_runtime_env_switch

    path = tmp_path / "runtime_env.json"
    path.write_text(_json.dumps({
        "PROBEEP_NORMAL_ADMISSION_PROFILE": "/work/profile.json",
        "PROBEEP_MUSA_GPU_REPLICA_CACHE": 0,
        "PATH": "/usr/bin",  # only PROBEEP_* names may be touched
    }))
    saved = {name: _os.environ.get(name) for name in (
        "PROBEEP_NORMAL_ADMISSION_PROFILE", "PROBEEP_MUSA_GPU_REPLICA_CACHE")}
    try:
        _os.environ.pop("PROBEEP_NORMAL_ADMISSION_PROFILE", None)
        applied = apply_runtime_env_switch(str(path))
        assert applied == ("PROBEEP_MUSA_GPU_REPLICA_CACHE",
                           "PROBEEP_NORMAL_ADMISSION_PROFILE")
        assert _os.environ["PROBEEP_NORMAL_ADMISSION_PROFILE"] == "/work/profile.json"
        assert _os.environ["PROBEEP_MUSA_GPU_REPLICA_CACHE"] == "0"
        # A host without the overlay keeps running from its environment.
        assert apply_runtime_env_switch(str(tmp_path / "absent.json")) == ()
        path.write_text("not json")
        assert apply_runtime_env_switch(str(path)) == ()
    finally:
        for name, value in saved.items():
            if value is None:
                _os.environ.pop(name, None)
            else:
                _os.environ[name] = value


def test_step8_device_and_lag1_choice_tables_include_intra_replicas() -> None:
    """`choice_table_device(include_intra=True)` and `AsyncLag1CrossPlanner`
    must retain non-owner same-server replicas while still excluding owner slots."""
    import torch
    from probeep_runtime.expert_migration import (
        AsyncLag1CrossPlanner,
        choice_table_device,
    )

    # world=4, home=2, slots=3, ranks_per_server=2.
    # Expert 0 (owner rank 0, server 0) placed on rank 1 (intra, slot 2 -> 5)
    # and rank 2 (cross, slot 2 -> 8), plus redundantly on rank 0 (owner -> ignored).
    placed = torch.tensor([[0], [0], [0], [-1]], dtype=torch.int32)
    ready_mask = torch.ones((4, 1), dtype=torch.bool)
    table, counts = choice_table_device(
        placed, home=2, slots=3, world=4, ranks_per_server=2,
        ready_mask=ready_mask, max_choices=5, include_intra=True)
    assert int(counts[0].item()) == 3
    assert table[0, :3].tolist() == [0, 5, 8]

    # AsyncLag1CrossPlanner includes intra-node non-owner slots when ready.
    planner = AsyncLag1CrossPlanner(world=4, home=2, slots=3, device="cpu")
    planner.side_stream = None
    planner.copy_event = None
    planner.pinned_rows = placed.clone()
    planner.pinned_counts = torch.zeros((4, 8), dtype=torch.int32)
    planner.pending = True
    assert planner.poll_and_commit(
        ranks_per_server=2, limit=0, slot_ready_fn=lambda d, s, **kw: True,
        admitted_now=None)
    assert int(planner.committed_route_counts[0].item()) == 3
    assert planner.committed_choice_table[0, :3].tolist() == [0, 5, 8]


def test_step8_normal_admission_costs_propagates_observed_reuse_horizon() -> None:
    """`_normal_admission_costs` populates endogenous `horizon` from observed
    reuses/plans when the profile leaves `horizon <= 1`."""
    from probeep_runtime.musa_experts import MusaExpertRuntime

    rt = MusaExpertRuntime.__new__(MusaExpertRuntime)
    rt.rank = 0
    rt.normal_admission = {
        "ms_per_route": 0.0005,
        "transfer_ms": 1.0,
        "transfer_ms_local": 0.25,
        "control_ms": 0.05,
        "route_ms": 0.00001,
        "min_gain_ms": 0.1,
    }
    rt.eager_forward_count = 10
    rt.placement_reuse_calls = 8  # 8 reuses over 2 plans -> horizon = 4
    rt._normal_sample_frame_noise = lambda: None
    costs = rt._normal_admission_costs()
    assert costs["horizon"] == 4


def test_step9_device_admit_caches_host_rows_for_sync_weights() -> None:
    """When `PROBEEP_CROSS_SERVER_PRICE=1` runs on the device planner, the host
    readback inside `_cross_admit_from_device` is saved to
    `_cross_admit_replicas_host` and forwarded to `_cross_plan_replicas_host` so
    `sync_weights` does not read `self.replicas` back from the GPU a second time."""
    import torch
    from probeep_runtime.musa_experts import MusaExpertRuntime

    source = _cross_experts_source()
    plan = source[source.index("def _plan_impl("):]
    plan = plan[:plan.index("\n    def ")]
    assert 'getattr(\n                                self, "_cross_admit_replicas_host", None)' in plan

    rt = MusaExpertRuntime.__new__(MusaExpertRuntime)
    captured = {}

    def fake_admit(rows):
        captured["rows"] = rows
        return {(1, 0)}

    rt._normal_cross_admit = fake_admit
    placed_t = torch.tensor([[2], [0]], dtype=torch.int32)
    admitted = rt._cross_admit_from_device(placed_t)
    assert admitted == {(1, 0)}
    assert captured["rows"] == [[2], [0]]
    assert rt._cross_admit_replicas_host == ((2,), (0,))
def test_cross_publish_cap_preserves_complete_same_server_group(monkeypatch):
    import ast
    import os
    from pathlib import Path
    from types import SimpleNamespace

    path = Path(__file__).with_name("musa_experts.py")
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef)
               and n.name == "MusaExpertRuntime")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_cross_publish_todo")
    scope = dict(os=os)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    state = SimpleNamespace(home=16, world=16, _cross_ready_version=0,
        _cross_posted_pairs={}, _cross_publish_bookkeeping=lambda **kw: None,
        _cross_server_pair_cap=lambda: 3)
    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", "8")
    monkeypatch.delenv("PROBEEP_CROSS_SERVER_OFF_FILE", raising=False)
    local = [(1, 16 + i, i) for i in range(4)]
    remote = [(8, 16 + i, i + 4) for i in range(4)]
    todo = scope["_cross_publish_todo"](state, local + remote, weight_version=0)
    assert [item for item in todo if item[0] == 1] == local
    assert [item for item in todo if item[0] == 8] == remote[:3]
