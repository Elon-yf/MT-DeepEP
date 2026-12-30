"""Restore the missing EP reduction group in the pinned prefill recorder."""
import hashlib

SOURCE = '33861a7b6af9a10543eb8c4b31c49044612496543470bba6ee05d03e7073893c'


def patch_recorder(src, arm, timing):
    if arm not in ('A', 'D') or type(timing) is not bool:
        raise ValueError('expected a private prefill replay')
    if hashlib.sha256(src.encode()).hexdigest() != SOURCE:
        raise RuntimeError('unexpected f6 expert recorder or duplicate patch')
    # The native dump() always all-reduces logical counts, even when
    # per-forward utilization reporting is disabled.
    anchor = '        self._enable = reports_expert_balancedness()'
    setup = """        ep = get_moe_ep_group()
        if (len(ep.ranks) != 8 or self._expert_location_metadata.ep_size != 8
                or ep.device_group is None):
            raise RuntimeError("Qwen4 prefill recorder requires EP8")
        self._metrics_reduce_group = ep
        self._metrics_reduce_root = ep.ranks[0]
        self._is_metrics_reduce_root = ep.rank_in_group == 0
        logger.info("Q4_EP_REDUCE_LOCAL rank=%d root=%d", ep.rank_in_group, ep.ranks[0])
"""
    if src.count(anchor) != 1 or src.count('self._server_args.device') != 2:
        raise RuntimeError('unexpected recorder boundaries')
    return src.replace(anchor, setup + anchor).replace(
        'self._server_args.device', 'get_device_namespace().device')
