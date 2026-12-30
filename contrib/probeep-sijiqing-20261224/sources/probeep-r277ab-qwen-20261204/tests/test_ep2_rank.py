"""Run both real one-shot wrappers against CPU stand-ins for SGLang and MUSA."""
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapter import ep2_rank as rank


def fixture(host="79", r=0):
    modules = {}

    def mod(name, **attrs):
        if name not in modules:
            node = modules[name] = ModuleType(name)
            parent, _, child = name.rpartition(".")
            if parent:
                setattr(mod(parent), child, node)
        vars(modules[name]).update(attrs)
        return modules[name]

    class Expert:
        def forward_unquantized_deepep_ll(self, dispatch_output):
            return dispatch_output

    class Runtime:
        def forward(self, result, **kwargs):
            return result

    class Buffer:
        pass

    class LL(NS):
        pass

    d = host == "22"
    doc = dict(run_id="ep2-check", host=host, physical_cards=[2, 5])
    bf = object()
    device = NS(type="musa", index=r)
    uid = UUID(int=2*int(host)+r)
    props = NS(uuid=uid.bytes if r else "GPU-" + str(uid))
    mod("torch", bfloat16=bf, musa=NS(current_device=lambda: r, get_device_properties=lambda _: props))
    mod("torch.distributed", get_rank=lambda g=(0, 1): g.index(r),
        get_world_size=lambda g=(0, 1): len(g), get_process_group_ranks=list)
    tp = NS(device_group=(0, 1))
    ep = NS(device_group=(0, 1))
    mod("sglang.srt.distributed", get_moe_tensor_parallel_world_size=lambda: 1,
        get_pp_group=lambda: NS(device_group=(r,)))
    mod("sglang.srt.distributed.parallel_state", get_moe_ep_group=lambda: ep, get_tp_group=lambda: tp)
    mod("sglang.srt.layers.dp_attention", get_attention_dp_size=lambda: 1, get_attention_tp_group=lambda: tp)
    mod("sglang.srt.layers.moe", get_moe_a2a_backend=lambda: NS(is_deepep=lambda: True))
    service = NS(disaggregation_mode="decode" if d else "prefill")
    mod("sglang.srt.server_args", get_global_server_args=lambda: service)
    buf = Buffer()
    buf.group, buf.rank, buf.low_latency_mode = ep.device_group, r, d
    deep = mod("sglang.srt.layers.moe.token_dispatcher.deepep", Buffer=Buffer, DeepEPLLDispatchOutput=LL,
               DeepEPBuffer=NS(_buffer=buf, _dispatch_mode="low_latency"),
               DeepEPDispatchMode=NS(LOW_LATENCY="low_latency"))
    if d:
        mod("sglang.srt.layers.moe.ep_moe.layer", DeepEPMoE=Expert)
        cls, name = Expert, "forward_unquantized_deepep_ll"
    else:
        mod("probeep_runtime.musa_prefill", HighThroughputExpertRuntime=Runtime)
        cls, name = Runtime, "forward"
    owners = [cls() for _ in range(48)]

    def tensor(*shape):
        return NS(shape=shape, ndim=len(shape), device=device, dtype=bf)

    data = LL(hidden_states=tensor(64, 128, 2048), hidden_states_scale=None) if d else object()
    for i, owner in enumerate(owners):
        if d:
            owner.layer_id, owner.moe_ep_rank = i, r
            owner.num_local_experts, owner.num_experts = 64, 128
            owner.w13_weight, owner.w2_weight = tensor(64, 1536, 2048), tensor(64, 2048, 768)
        else:
            owner.diagnostic_layer, owner.rank, owner.world = i, r, 2
            owner.slots, owner.home, owner.ffn = 80, 64, object()
            owner.home_weights = [tensor(64, 768, 2048), tensor(64, 768, 2048), tensor(64, 2048, 768)]
            owner.buffer, owner.metadata = buf, buf.group
    return NS(**locals())


class RankTests(TestCase):
    def observe(self, f):
        self.enterContext(patch.dict(sys.modules, f.modules))
        self.enterContext(patch.dict(os.environ, {"R277AB_EP2_RANK_JSON": json.dumps(f.doc)}))
        written = self.enterContext(patch.object(os, "write", side_effect=lambda fd, b: len(b)))
        rank.install(decode=f.d)
        return written

    def test_all_six_emit_one_real_path_receipt_and_restore(self):
        for host in ("79", "83", "22"):
            for r in range(2):
                with self.subTest(host=host, rank=r):
                    f = fixture(host, r)
                    native = getattr(f.cls, f.name)
                    written = self.observe(f)
                    for owner in f.owners:
                        written.assert_not_called()
                        self.assertIs(getattr(owner, f.name)(f.data), f.data)
                    self.assertIs(getattr(f.cls, f.name), native)
                    for owner in f.owners:
                        self.assertIs(getattr(owner, f.name)(f.data), f.data)
                    written.assert_called_once()
                    fd, line = written.call_args.args
                    self.assertEqual(fd, 1)
                    self.assertLessEqual(len(line), 1500)
                    self.assertEqual(line.count(b"\n"), 1)
                    prefix, raw = line.split(b" ", 1)
                    self.assertEqual(prefix, b"PROBEEP_EP2_RANK")
                    row = json.loads(raw)
                    self.assertEqual((row["host"], row["pid"], row["rank"], row["ep_rank"], row["logical_gpu"]),
                                     (host, os.getpid(), r, r, r))
                    self.assertEqual((row["gpu_uuid"], row["physical_gpu_expected"]), (str(f.uid), [2, 5][r]))
                    self.assertEqual((row["role"], row["deepep_mode"]), ("decode", "low_latency") if f.d
                                     else ("prefill", "normal"))
                    self.assertEqual(row["home_experts"], list(range(64*r, 64*r + 64)))
                    self.assertEqual(row["observed_layers"], 48)
                    self.assertEqual([row[k] for k in ("world_size", "tp_size", "ep_size", "moe_tp_size",
                                                       "attn_tp_size", "pp_size", "dp_size")], [2, 2, 2, 1, 2, 1, 1])
                    self.doCleanups()

    def test_invalid_observations_produce_no_success_line(self):
        cases = [
            ("79", lambda f: setattr(f.ep, "device_group", (1, 0))),
            ("83", lambda f: setattr(f.props, "uuid", bytes(16))),
            ("79", lambda f: setattr(f.owners[-1], "diagnostic_layer", 45)),
            ("79", lambda f: setattr(f.owners[15], "home", 63)),
            ("79", lambda f: setattr(f.owners[-1].home_weights[1], "dtype", "float32")),
            ("83", lambda f: setattr(f.buf, "low_latency_mode", True)),
            ("83", lambda f: setattr(f.service, "disaggregation_mode", "decode")),
            ("22", lambda f: setattr(f.deep.DeepEPBuffer, "_dispatch_mode", "normal")),
            ("22", lambda f: setattr(f.data, "hidden_states_scale", "fp8")),
            ("22", lambda f: setattr(f.owners[-1], "moe_ep_rank", 1)),
            ("22", lambda f: setattr(f.device, "index", 1)),
        ]
        for i, (host, change) in enumerate(cases):
            with self.subTest(case=i):
                f = fixture(host)
                written = self.observe(f)
                change(f)
                with self.assertRaises(RuntimeError):
                    for owner in f.owners:
                        getattr(owner, f.name)(f.data)
                written.assert_not_called()
                self.doCleanups()

    def test_spawned_decode_reinstalls_without_launching_server_recursively(self):
        for entry in ("__main__", "__mp_main__"):
            with self.subTest(entry=entry):
                f = fixture("22")
                native = getattr(f.cls, f.name)
                with patch.dict(sys.modules, f.modules), patch.object(runpy, "run_module") as launch, \
                     patch.dict(os.environ, {"R277AB_EP2_RANK_JSON": json.dumps(f.doc)}):
                    runpy.run_path(rank.__file__, run_name=entry)
                    self.assertIsNot(getattr(f.cls, f.name), native)
                    if entry == "__main__":
                        launch.assert_called_once_with("sglang.launch_server", run_name="__main__")
                    else:
                        launch.assert_not_called()

    def test_launch_envelope_cannot_inject_hardware_or_parallelism(self):
        doc = fixture().doc
        for change in (dict(rank=0), dict(gpu_uuid="pretend"), dict(physical_cards=[False, 2]),
                       dict(physical_cards=[2, 2]), dict(host="22")):
            with self.assertRaises(RuntimeError):
                rank._identity(json.dumps({**doc, **change}), False)


class FrozenPrices(TestCase):
    def setUp(self):
        self.tmp = self.enterContext(TemporaryDirectory())
        self.profile_path = Path(self.tmp) / "ep2_frozen_prices.py"
        self.enterContext(patch.object(rank, "__file__", str(Path(self.tmp) / "ep2_rank.py")))
        self.enterContext(patch.dict(os.environ, {"MTHREADS_VISIBLE_DEVICES": "2,5"}))
        self.names = ("ms_per_route", "transfer_ms", "route_ms", "control_ms", "rebuild_ms", "min_gain_ms")
        self.measured = {k: float(i + 1) for i, k in enumerate(self.names)}
        self.profile = dict(run_id="ep2-check", baseline="ep2-origin", sha256="c" * 64,
                            cards={h: [2, 5] for h in ("79", "83", "22")},
                            uuids={h: [str(UUID(int=2*int(h)+r)) for r in (0, 1)]
                                   for h in ("79", "83", "22")},
                            prices={h: [dict.fromkeys(self.names, float(int(h) + i)) for i in range(48)]
                                    for h in ("79", "83")})
        self.written = self.enterContext(patch.object(os, "write", side_effect=lambda fd, b: len(b)))

    def prepare(self, host="83", r=1):
        f = fixture(host, r)
        for owner in f.owners:
            owner.calibration = dict(self.measured, token_plane_ms=[[1], [2]])
        f.calls = []
        def placement(owner, result):
            f.calls.append(dict(owner.calibration))
            return result
        f.cls.forward = placement
        return f

    def test_first_placement_uses_the_right_host_and_layer_then_restores(self):
        self.profile_path.write_text("PROFILE = " + repr(self.profile))
        for host in ("79", "83"):
            for r in (0, 1):
                f = self.prepare(host, r)
                native = f.cls.forward
                self.written.reset_mock()
                with self.subTest(host=host, rank=r), patch.dict(sys.modules, f.modules), \
                        patch.dict(os.environ, {"R277AB_EP2_RANK_JSON": json.dumps(f.doc)}):
                    rank.install()
                    for i, owner in enumerate(f.owners):
                        self.assertIs(owner.forward(f.data), f.data)
                        expected = self.profile["prices"][host][i]
                        self.assertEqual(f.calls[i], dict(expected, token_plane_ms=[[1], [2]]))
                        fd, line = self.written.call_args_list[i].args
                        self.assertEqual((fd, line.count(b"\n")), (1, 1))
                        self.assertLessEqual(len(line), 1500)
                        prefix, raw = line.split(b" ", 1)
                        self.assertEqual(prefix, b"PROBEEP_EP2_PRICES")
                        row = json.loads(raw)
                        self.assertEqual(row["phase"], "after_first_forward")
                        self.assertEqual((row["rank"], row["gpu_uuid"], row["host"], row["layer"]),
                                         (r, str(f.uid), host, i))
                        self.assertEqual((row["applied"], row["measured"]), (expected, self.measured))
                        self.assertEqual(row["sha256"], self.profile["sha256"])
                    self.assertIs(f.cls.forward, native)
                    self.assertTrue(self.written.call_args.args[1].startswith(b"PROBEEP_EP2_RANK "))
                    for owner in f.owners:
                        owner.calibration["transfer_ms"] = 777.
                        owner.forward(f.data)
                        self.assertEqual(f.calls[-1]["transfer_ms"], 777.)
                    self.assertEqual(self.written.call_count, 49)

    def test_failed_forward_or_calibration_drift_never_emits_adoption(self):
        for drift in (False, True):
            f = self.prepare()
            def forward(owner, data):
                self.written.assert_not_called()
                if not drift:
                    raise RuntimeError("forward failed")
                owner.calibration["transfer_ms"] += 1.
                return data
            f.cls.forward = forward
            with self.subTest(drift=drift), patch.dict(sys.modules, f.modules):
                rank._watch(f.cls, f.name, f.doc, False, profile=self.profile)
                with self.assertRaisesRegex(RuntimeError, "calibration changed" if drift else "forward failed"):
                    f.owners[0].forward(f.data)
                self.written.assert_not_called()

    def test_wrong_card_or_rank_or_invalid_live_calibration_stops_before_placement(self):
        for change in (lambda f: setattr(f.props, "uuid", str(UUID(int=777))),
                       lambda f: setattr(f.owners[0], "rank", 0),
                       lambda f: setattr(f.owners[0], "diagnostic_layer", 1),
                       lambda f: setattr(f.device, "index", 0),
                       lambda f: f.owners[0].calibration.update(route_ms=float("nan"))):
            f = self.prepare()
            change(f)
            with patch.dict(sys.modules, f.modules):
                rank._watch(f.cls, f.name, f.doc, False, profile=self.profile)
                with self.assertRaises(RuntimeError):
                    f.owners[0].forward(f.data)
            self.assertEqual(f.calls, [])
            self.written.assert_not_called()

    def test_reject_invalid_frozen_prices_before_the_first_layer(self):
        for change in (lambda p: p["cards"].update({"83": [5, 2]}),
                       lambda p: p["cards"].update({"83": [1, 5]}),
                       lambda p: p.update(run_id="other-run"),
                       lambda p: p["prices"]["79"].pop(),
                       lambda p: p["prices"]["83"][-1].update(ms_per_route=0),
                       lambda p: p["prices"]["83"][-1].update(min_gain_ms=-1),
                       lambda p: p["prices"]["83"][-1].update(control_ms=float("inf")),
                       lambda p: p["prices"]["83"][-1].update(transfer_ms=False)):
            f = self.prepare()
            profile = json.loads(json.dumps(self.profile))
            change(profile)
            native = f.cls.forward
            with self.assertRaises(RuntimeError):
                rank._watch(f.cls, f.name, f.doc, False, profile=profile)
            self.assertIs(f.cls.forward, native)
            self.written.assert_not_called()

    def test_decode_never_imports_a_prefill_price_module(self):
        self.profile_path.write_text("raise AssertionError('Decode must not read prices')")
        f = fixture("22")
        with patch.dict(sys.modules, f.modules), patch.dict(os.environ, {"R277AB_EP2_RANK_JSON": json.dumps(f.doc)}):
            rank.install(decode=True)
            for owner in f.owners:
                getattr(owner, f.name)(f.data)
        self.written.assert_called_once()
        self.assertTrue(self.written.call_args.args[1].startswith(b"PROBEEP_EP2_RANK "))
