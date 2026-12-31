"""Private prefill diagnostic. No model inputs or outputs are copied to host.

Use an empty Q4CLOCK_DIR for each run. Optional Q4CLOCK_ARM_FILE contains one
label (publish atomically between requests); remove it to disarm. Each label
has a separate eligible-forward sampling budget. Drain on the next non-captured
forward or call flush() off the serving path, after the last diagnostic batch.
"""
import atexit
import json
import os
import re
from collections import Counter, deque
from pathlib import Path


POINTS = ("dispatch_enter", "dispatch_barrier", "dispatch_join",
          "combine_enter", "combine_barrier", "combine_join")
STAGES = ("dispatch_barrier", "dispatch", "expert_interval", "combine_barrier", "combine")


class Clock:
    def __init__(self, env=None, torch=None):
        env = os.environ if env is None else env
        self.directory = env.get("Q4CLOCK_DIR")
        self.torch = torch
        self.active = self.open = False
        self.pending = deque()
        self.sink = None
        self.step = 0
        self.eligible, self.samples = Counter(), Counter()
        self.rank = None
        self.layout = None
        if not self.directory:
            return
        self.directory = Path(self.directory)
        self.run = env.get("Q4CLOCK_RUN") or self.directory.name
        self.arm_file = env.get("Q4CLOCK_ARM_FILE")
        self.layers = int(env.get("Q4CLOCK_LAYERS", 40))
        self.ranks = int(env.get("Q4CLOCK_RANKS", 8))
        self.limit = int(env.get("Q4CLOCK_LIMIT", 12))
        self.minimum = int(env.get("Q4CLOCK_MIN_ROWS", 1024))
        self.every = int(env.get("Q4CLOCK_EVERY", 1))
        self.skip = int(env.get("Q4CLOCK_SKIP", 0))
        if min(self.layers, self.ranks, self.limit, self.minimum, self.every) < 1 or self.skip < 0:
            raise ValueError("invalid Q4CLOCK sampling configuration")

    def _label(self):
        if not self.arm_file:
            return "default"
        try:
            label = Path(self.arm_file).read_text(encoding="ascii").strip()
        except FileNotFoundError:
            return None
        if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", label):
            raise ValueError("invalid Q4CLOCK_ARM_FILE label")
        return label

    def _write(self, record):
        if record.get("arm") == "ffn_guard":
            # A check failure must never enter a timed sample file.
            with (self.directory / f"ffn-guard-rank{self.rank}.jsonl").open("a") as sink:
                print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=sink)
            return
        if self.sink is None:
            self.directory.mkdir(exist_ok=True, parents=True)
            self.sink = (self.directory / f"q4clock-rank{self.rank}.jsonl").open("x")
        print(json.dumps(record, separators=(",", ":"), allow_nan=False),
              file=self.sink, flush=True)

    def _reject(self, reason):
        self.active = False
        self.events = []
        self._write(dict(self.meta, invalid=reason))

    def begin_forward(self, input_rows=None):
        if not self.directory:
            return
        if self.open and self.active:
            self._reject("missing end_forward")
        self.step += 1
        self.open = self.active = False
        if self.torch is None:
            import torch
            self.torch = torch
        if self.torch.musa.is_current_stream_capturing():
            return
        self.drain()
        if input_rows is not None and input_rows < self.minimum:
            return
        label = self._label()
        if label is None or self.samples[label] >= self.limit:
            return
        dist = self.torch.distributed
        rank = dist.get_rank()
        if self.rank is None:
            self.rank = rank
        self.meta = dict(run=self.run, arm=label, step=self.step, rank=self.rank,
                         world=self.ranks, stages=STAGES, layers=self.layers)
        if self.layout is not None:
            self.meta["epoch"], self.meta["layout_sha256"] = self.layout
        if rank != self.rank or not 0 <= rank < self.ranks or dist.get_world_size() != self.ranks:
            self._reject("rank or world changed")
            return
        self.stream = self.torch.musa.current_stream()
        self.meta["stream"] = int(self.stream.musa_stream)
        self.events = []
        self.outer = []
        self.current_layer = None
        self.open = self.active = True
        self.sampled = (self.eligible[label] >= self.skip
                        and (self.eligible[label] - self.skip) % self.every == 0)

    def layer(self, layer_id):
        if self.active:
            self.current_layer = layer_id
            if self.sampled:
                self._edge(layer_id, 0)

    def leave(self, layer_id):
        if self.active and self.sampled:
            self._edge(layer_id, 1)

    def _edge(self, layer, side):
        if (self.torch.musa.is_current_stream_capturing()
                or self.torch.musa.current_stream() != self.stream
                or len(self.outer) != layer * 2 + side or layer >= self.layers):
            self._reject("missing or unordered inclusive MoE boundary")
            return
        event = self.torch.musa.Event(enable_timing=True)
        event.record()
        self.outer.append(event)

    def start(self, topk_ids, layer_id=None):
        if not self.active:
            return
        if layer_id is None:
            layer_id = self.current_layer
        self.current_layer = None
        if len(topk_ids.shape) != 2 or topk_ids.shape[1] != 8:
            self._reject("expected Qwen4 Top8")
            return
        rows = int(topk_ids.shape[0])
        if rows < self.minimum:
            # Reject the entire forward, even when only a later layer is short.
            self.active = False
            self.events = []
            return
        if (layer_id != len(self.events) or len(self.events) >= self.layers
                or (self.events and len(self.events[-1]) != len(POINTS))):
            self._reject("missing, repeated or out-of-order layer")
            return
        if self.meta.setdefault("rows", rows) != rows:
            self._reject("row count changed within forward")
            return
        self.events.append([])
        self.mark("dispatch_enter")

    def mark(self, point):
        if not self.active:
            return
        if self.torch.musa.is_current_stream_capturing():
            self.active = False
            self.events = []
            return
        if (not self.events or len(self.events[-1]) >= len(POINTS)
                or POINTS[len(self.events[-1])] != point):
            self._reject(f"unexpected mark {point}")
            return
        if self.torch.musa.current_stream() != self.stream:
            self._reject("stream changed within forward")
            return
        event = None
        if self.sampled:
            event = self.torch.musa.Event(enable_timing=True)
            event.record()
        self.events[-1].append(event)

    def end_forward(self):
        self.open = False
        if not self.active:
            return
        self.active = False
        if len(self.events) != self.layers or len(self.events[-1]) != len(POINTS):
            self._reject("incomplete forward")
            return
        if self.torch.distributed.get_rank() != self.rank:
            self._reject("rank changed within forward")
            return
        arm = self.meta["arm"]
        self.eligible[arm] += 1
        if self.sampled:
            if len(self.outer) != 2 * self.layers:
                self._reject("incomplete inclusive MoE sample")
                return
            if len(self.pending) >= 8:
                self._reject("event drain stalled")
                return
            self.samples[arm] += 1
            self.meta.update(sample=self.samples[arm], eligible=self.eligible[arm])
            if arm == "ffn_guard":
                # Only host metadata. No event synchronization or staged output.
                self._write(self.meta)
                self.events = []
                return
            self.pending.append((self.meta, self.events, self.outer))
            self.drain()
        self.events = []

    def drain(self, wait=False):
        while self.pending:
            record, layers, outer = self.pending[0]
            last = outer[-1]
            if wait:
                last.synchronize()
            elif not last.query():
                break
            # No cross-rank timestamps: each pair is on the same ordered stream.
            times = [[a.elapsed_time(b) for a, b in zip(row, row[1:])] for row in layers]
            inclusive = [a.elapsed_time(b) for a, b in zip(outer[::2], outer[1::2])]
            self._write(dict(record, times_ms=times, moe_inclusive_ms=inclusive))
            self.pending.popleft()

    def flush(self):
        if self.active:
            self._reject("missing end_forward at flush")
        self.drain(wait=True)


clock = Clock()
if clock.directory:
    atexit.register(clock.flush)
