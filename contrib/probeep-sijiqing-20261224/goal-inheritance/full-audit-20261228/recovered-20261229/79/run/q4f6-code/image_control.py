"""Add the G18 manual-once control API to the private f6ade2cf prefill process."""
import hashlib


IO_SHA256 = "24f891dac4eb38f670be3244e0135bcf77a53bab646a598d7cd47e0922340f60"
SCHEDULER_SHA256 = "0edc5d805edaee13f9c0eed7956c455e86b1fb230469b90348c4d1869bf06a79"
TOKENIZER_SHA256 = "8a57a3710fac18cfdcc5b47249127ea43d44bf41d590e44ef8667ff59e3d7697"
HTTP_SHA256 = "05174a395634a9062502eecaef2a0085d9d7df527cb09aa8c340a5914be62001"


def _check(src, arm, timing, digest):
    if arm not in ("A", "D") or type(timing) is not bool:
        raise ValueError("Expected prefill arm A/D and a boolean timing flag")
    if hashlib.sha256(src.encode()).hexdigest() != digest:
        raise RuntimeError("Unexpected f6ade2cf control source or duplicate patch")


def _one(src, old, new):
    if src.count(old) != 1:
        raise RuntimeError(f"Unexpected f6ade2cf control boundary: {old[:60]!r}")
    return src.replace(old, new, 1)


def patch_io(src: str, arm: str, timing: bool) -> str:
    _check(src, arm, timing, IO_SHA256)
    src = _one(src, "    DUMP_RECORD = 3\n", """    DUMP_RECORD = 3
    EPLB_ONCE_STATUS = 4
    REBALANCE_ONCE = 5
""")
    anchor = "class ExpertDistributionReqOutput(BaseReq, kw_only=True):\n"
    return _one(src, anchor + "    pass\n", anchor + '''    success: bool = False
    message: str = ""
    status: Optional[Dict[str, Any]] = None

    @staticmethod
    def valid_once_status(status, state):
        return (
            isinstance(status, dict)
            and status.get("manual_once") is True
            and state in ("collecting", "completed")
            and status.get("state") == state
            and type(status.get("completed_rebalances")) is int
            and status["completed_rebalances"] == int(state == "completed")
            and status.get("recording") is (state == "collecting")
        )
''')


_SCHEDULER = '''    def _q4_once_control(self, req):
        # This runs synchronously inside process_input_requests, between
        # forwards. No rank may start the updater on a local idle check alone.
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

        dist = torch.distributed
        reply = ExpertDistributionReqOutput
        apply = req.action == ExpertDistributionReqType.REBALANCE_ONCE
        group = self.tp_cpu_group
        width = dist.get_world_size(group=group)
        rank = dist.get_rank(group=group)

        def unanimous(ready, state):
            # TP is the group that broadcast the request. Require exactly
            # the same EP membership/order before entering EP collectives.
            key = (req.rid, req.action.value, __ARM__, state, True)
            votes = [None] * width
            dist.all_gather_object(votes, (rank, (*key[:-1], bool(ready))), group=group)
            return width == 8 and votes == [(i, key) for i in range(8)]

        status = None
        ready = False
        state = None
        try:
            p = get_parallel()
            manager = self.tp_worker.model_runner.eplb_manager
            status = manager.once_status()
            state = status["state"]
            ready = (
                bool(req.rid)
                and p.tp_size == p.moe_ep_size == width == 8
                and p.num_dp_ranks == p.pp_size == 1
                and self.disaggregation_mode == DisaggregationMode.PREFILL
                and list(p.moe_ep_group.ranks) == list(self.tp_group.ranks)
                and p.moe_ep_group.rank_in_group == self.tp_group.rank_in_group == rank
                and len(self.tp_group.ranks) == 8
                and manager._rebalance_disabled_reason is None
                and ElasticEPStateManager.instance() is None
                and reply.valid_once_status(status, state)
                and (not apply or (
                    state == "collecting" and not self._deferred_input_requests
                    and not self._engine_paused and self.is_fully_idle()
                ))
            )
        except Exception:
            # A broken local manager must still cast a negative vote.
            logger.exception("Manual-once EPLB readiness check failed")
        if not unanimous(ready, state):
            return reply(rid=req.rid, message="EP8 did not agree on readiness or state")
        if not apply:
            return reply(rid=req.rid, success=True, message="OK", status=status)

        # Do not catch updater exceptions: a partially written layout is fatal.
        success, message = manager.rebalance_once()
        status = manager.once_status()
        done = success is True and reply.valid_once_status(status, "completed")
        if not unanimous(done, "completed"):
            raise RuntimeError("EP8 manual-once commit was not unanimous")
        return reply(rid=req.rid, success=True, message=message, status=status)

'''


def patch_scheduler(src: str, arm: str, timing: bool) -> str:
    _check(src, arm, timing, SCHEDULER_SHA256)
    anchor = """    def expert_distribution_handle(self, recv_req: ExpertDistributionReq):
        action = recv_req.action
"""
    return _one(src, anchor, _SCHEDULER.replace("__ARM__", repr(arm)) + anchor + '''        if action in (ExpertDistributionReqType.EPLB_ONCE_STATUS,
                      ExpertDistributionReqType.REBALANCE_ONCE):
            return self._q4_once_control(recv_req)
''')


_TOKENIZER = '''    async def eplb_once_control(self, *, status_only: bool):
        from uuid import uuid4

        if type(status_only) is not bool:
            raise TypeError("status_only must be a bool")
        if get_parallel().num_dp_ranks != 1:
            return {"success": False, "results": []}
        self.auto_create_handle_loop()
        action = (ExpertDistributionReqType.EPLB_ONCE_STATUS if status_only
                  else ExpertDistributionReqType.REBALANCE_ONCE)
        req = ExpertDistributionReq(action=action, rid=uuid4().hex)
        # One DP reply, after the scheduler has agreed across all eight ranks.
        # Keep the FIFO slot alive if the HTTP caller disconnects mid-operation.
        replies = await asyncio.shield(self.expert_distribution_communicator(req))
        if len(replies) != 1 or replies[0].rid != req.rid:
            return {"success": False, "results": []}
        r = replies[0]
        ok = r.success is True and (
            r.valid_once_status(r.status, "completed")
            or (status_only and r.valid_once_status(r.status, "collecting"))
        )
        return {"success": ok, "results": [
            {"success": ok, "message": r.message, "status": r.status}
        ]}

'''


def patch_tokenizer(src: str, arm: str, timing: bool) -> str:
    _check(src, arm, timing, TOKENIZER_SHA256)
    anchor = "    async def start_expert_distribution_record(self: TokenizerManager):\n"
    return _one(src, anchor, _TOKENIZER + anchor)


_HTTP = '''async def _q4_once_response(request: Request, *, status_only: bool):
    from ipaddress import ip_address

    # Direct local clients only. Do not trust proxy-rewritten client addresses.
    try:
        local = request.client is not None and ip_address(request.client.host).is_loopback
    except ValueError:
        local = False
    if (not local or not app.is_single_tokenizer_mode
            or any(h in request.headers for h in ("forwarded", "x-forwarded-for", "x-real-ip", "origin"))):
        return ORJSONResponse(content={"error": "Forbidden"}, status_code=403)
    result = await _global_state.tokenizer_manager.eplb_once_control(status_only=status_only)
    return ORJSONResponse(content=result, status_code=200 if result["success"] else 409)


@app.get("/eplb_once_status")
@auth_level(AuthLevel.ADMIN_OPTIONAL)
async def eplb_once_status_async(request: Request):
    return await _q4_once_response(request, status_only=True)


@app.post("/rebalance_experts_once")
@auth_level(AuthLevel.ADMIN_OPTIONAL)
async def rebalance_experts_once_async(request: Request):
    return await _q4_once_response(request, status_only=False)


'''


def patch_http(src: str, arm: str, timing: bool) -> str:
    _check(src, arm, timing, HTTP_SHA256)
    anchor = '@app.api_route("/start_expert_distribution_record", methods=["GET", "POST"])\n'
    return _one(src, anchor, _HTTP + anchor)
