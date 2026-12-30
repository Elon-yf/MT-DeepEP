"""One-shot Qwen4 prefill EPLB for the pinned f6ade2cf image.

The private loader must register patch_eplb and patch_updater together.
Both operate on in-memory source only.  No checkpoint or image file is edited.
"""
import hashlib


MANAGER_SHA256 = "731e16230a38dafaa855663762be658f7a06997bba1ff75482359027e870c18e"
UPDATER_SHA256 = "786533e65bf662207d8046e64bce3a2562ded37c58c967aac446ab64501c8a15"


def _check(src, arm, timing, digest):
    if arm not in ("A", "D") or not isinstance(timing, bool):
        raise ValueError("Expected prefill arm A/D and a boolean timing flag")
    if hashlib.sha256(src.encode()).hexdigest() != digest:
        raise RuntimeError("Unexpected f6ade2cf EPLB source or duplicate patch")


def _one(src, old, new):
    if src.count(old) != 1:
        raise RuntimeError(f"Unexpected f6ade2cf EPLB boundary: {old[:60]!r}")
    return src.replace(old, new, 1)


_ONCE = '''    def on_forward_pass_end(self):
        # The distribution recorder operates independently. No automatic
        # trigger may race the explicit call after the replay guards drain.
        return None

    def once_status(self):
        return {
            "manual_once": self._manual_once,
            "state": self._once_state,
            "completed_rebalances": self._completed_rebalances,
            "recording": get_global_expert_distribution_recorder().recording,
        }

    def rebalance_once(self):
        """Scheduler calls synchronously on all EP ranks between forwards."""
        if not self._manual_once:
            return False, "Manual-once EPLB is disabled"
        if self._once_state != "collecting" or self._completed_rebalances != 0:
            return False, f"Cannot rebalance in state {self._once_state}"
        if self._rebalance_disabled_reason is not None:
            return False, str(self._rebalance_disabled_reason)
        recorder = get_global_expert_distribution_recorder()
        if not recorder.recording:
            return False, "Expert distribution recorder is not recording"
        if ElasticEPStateManager.instance() is not None:
            return False, "Manual-once EPLB requires non-elastic EP"
        self._once_state = "running"
        try:
            for _ in self.rebalance():
                pass
            if self._completed_rebalances != 1:
                raise RuntimeError("EPLB did not install the one-shot layout")
            torch.get_device_module().synchronize()
            dist.barrier(group=get_moe_ep_group().cpu_group)
            recorder.stop_record()
            if recorder.recording:
                raise RuntimeError("Expert distribution recorder did not stop")
            self._once_state = "completed"
            logger.info(
                "[EPLBManager] manual-once completed; count=%d; recorder stopped; layout frozen",
                self._completed_rebalances,
            )
            return True, "Rebalanced once; recorder stopped; layout frozen"
        except BaseException:
            # A partial update is terminal, even if no layout was published.
            self._once_state = "failed"
            raise
'''


def patch_eplb(src: str, arm: str, timing: bool) -> str:
    _check(src, arm, timing, MANAGER_SHA256)
    src = _one(src, '''        logger.info(
            f"[EPLBManager] system started, will rebalance per {self._rebalance_num_iterations} iterations."
        )
''', '''        self._manual_once = True
        self._completed_rebalances = 0
        self._once_state = "collecting"
        logger.info("[EPLBManager] system started, manual-once mode; periodic rebalance disabled")
''')
    src = _one(src, '''    def on_forward_pass_end(self):
        next(self._main_generator)
''', _ONCE)
    src = _one(src, "    def rebalance(self):\n", '''    def rebalance(self):
        if not self._manual_once or self._once_state != "running" or self._completed_rebalances != 0:
            return
''')
    original = '''        expert_location_metadata = self._compute_expert_location_metadata(
            logical_count,
            broadcast_over_world=is_post_scale_rebalance,
        )
'''
    select = original if arm == "A" else "        _q4policy.pause()\n"
    target = "expert_location_metadata" if arm == "A" else "None"
    args = f"{arm!r}, self, get_moe_ep_group(), get_global_expert_location_metadata()"
    src = _one(src, '''        # Check whether rebalancing is needed
        if not self._check_rebalance_needed(average_utilization_rate_over_window):
            return

''' + original, select + f"        expert_location_metadata = q4layout.prepare({args}, {target})\n")
    after = "        self._log_rebalance_layout_after_update(update_layer_ids=all_update_layer_ids)\n"
    verified = (
        "        self._completed_rebalances += 1\n"
        f"        q4layout.verify({args})\n"
        f"        log_layout({arm!r}, self._completed_rebalances)\n"
    )
    if arm == "D":
        verified += "        _q4policy.bind(self, get_moe_ep_group(), get_global_expert_location_metadata())\n"
    src = _one(src, after, after + verified)
    src += "\nfrom sglang.srt.distributed.parallel_state import get_moe_ep_group\n"
    src += "from gain_patch import log_layout\nimport q4layout\n"
    if arm == "D":
        src += "from q4probe import policy as _q4policy\n"
    return src


def patch_updater(src: str, arm: str, timing: bool) -> str:
    """Repair the image's generator/synchronous call mismatch without replacing P2P."""
    _check(src, arm, timing, UPDATER_SHA256)
    # The manager expects update() to return the missing-expert map, whereas
    # this image's update() yields and fails to forward its required chunk size.
    # Use one full logical-expert chunk, preserving native P2P batching.
    src = _one(src, '''        rebalance_experts_per_chunk: int,
        nnodes: int,
''', '''        nnodes: int,
''')
    src = _one(src, '''        missing_logical_experts_by_layers = yield from _update_expert_weights(
''', '''        updates = _update_expert_weights(
            rebalance_experts_per_chunk=new_expert_location_metadata.num_logical_experts,
''')
    src = _one(src, "        old_expert_location_metadata.update(\n", '''        while True:
            try:
                next(updates)
            except StopIteration as done:
                missing_logical_experts_by_layers = done.value
                break
        if not isinstance(missing_logical_experts_by_layers, dict):
            raise RuntimeError("Unexpected result from native EPLB expert updater")
        old_expert_location_metadata.update(
''')
    return src + "\nfrom sglang.srt.distributed.parallel_state import get_moe_ep_group\n"
