"""Static contract for stream-ordered route-map publication.

This test intentionally avoids importing torch/MUSA.  It protects the
CPU-side source contract used by the offline gate while the real device path
is unavailable: route-map publication must be non-blocking and its pinned host
buffers must remain alive until the stream-ordered copy can consume them.
"""

from pathlib import Path


SOURCE = Path(__file__).with_name("musa_experts.py")


def test_route_map_publication_is_nonblocking_and_lifetime_safe():
    source = SOURCE.read_text(encoding="utf-8")

    assert source.count(
        "self.route_map.copy_(route_map_host, non_blocking=True)"
    ) == 1
    assert "self.route_map.copy_(route_map_host, non_blocking=False)" not in source

    # The shared publication owner retains the pinned source for both callers.
    assert source.count("self._normal_route_map_hosts.append(route_map_host)") == 1
    assert source.count("pin_memory=self.route_map.device.type != \"cpu\"") == 1
    sync = source[source.index("def sync_weights("):source.index("def wait_normal_weights(")]
    assert sync.count("self._publish_normal_route_map(update, defer=direct_cross_routes)") == 2

    # Staging runs on the dedicated migration stream; both device copies must
    # remain explicitly asynchronous before the MCCL work is posted.
    assert source.count(
        "staged_packed.copy_(packed[home_slot], non_blocking=True)"
    ) == 1
    assert source.count(
        "staged_scale.copy_(scale[home_slot], non_blocking=True)"
    ) == 1
    assert "staged_packed.copy_(packed[home_slot])" not in source
    assert "staged_scale.copy_(scale[home_slot])" not in source
