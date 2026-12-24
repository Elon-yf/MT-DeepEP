"""Single prefetched BF16 transaction per target layer. No synthetic router or collective."""
from dataclasses import dataclass, replace
import hashlib
import json
import time


@dataclass(frozen=True)
class Key:
    batch: str
    layer: int
    version: int
    generation: int
    dst: int
    slot: int
    expert: int


def reroute_update(update, key, home, slots):
    """A cold real demand may choose another slot. Permute both slots atomically.

    Key.slot was EMPTY before prediction. The other slot is a real cold fill,
    hence neither contains live data needed by a retained expert.
    """
    if update is None:
        return update, None, False
    if (update.generation, update.weight_version) != (key.generation, key.version):
        raise RuntimeError("stale placement update")
    match = [s for d, s, e in update.transfers if (d, e) == (key.dst, key.expert)]
    if len(match) > 1:
        raise ValueError("duplicate cold real demand")
    if not match:
        return update, None, False
    a, b, d = match[0], key.slot, key.dst
    if not (home <= a < slots and home <= b < slots):
        raise ValueError("replica outside physical bank")
    def swap(x):
        return b if x == a else a if x == b else x
    residents = [list(row) for row in update.residents]
    if residents[d][a-home] != key.expert:
        raise ValueError("real placement does not name predicted expert")
    residents[d][a-home], residents[d][b-home] = residents[d][b-home], residents[d][a-home]
    perm = tuple(d*slots + swap(value % slots) if value // slots == d else value
                 for value in update.route_map)
    transfers = tuple((dst, swap(s) if dst == d else s, e) for dst,s,e in update.transfers
                      if (dst,s,e) != (d,a,key.expert))
    # Carry the correct map but forbid an unverified repeat-request fast path.
    return (replace(update, residents=tuple(map(tuple,residents)), transfers=transfers,
                    route_map=perm, request_key=None),
            (d*slots+a, d*slots+b) if a != b else None, True)


class PredictorReplica:
    """Attach only to a serialized target runtime. Global decisions precede P2P."""
    def __init__(self, layer, runtime, transfer_ops, emit=None):
        import torch
        self.torch = torch
        self.rt = runtime
        self.dev = torch.musa
        self.layer = int(layer)
        self.transfer_ops = transfer_ops
        self.emit = emit or (lambda x: print("PREDICTOR_REPLICA " + json.dumps(x,sort_keys=True), flush=True))
        self.ticket = None
        self.log = []
        self.payload = sum(w[0].numel()*w.element_size() for w in runtime.weights)
        self.actual_key = None
        self.finished = []  # timing measurements retained only when requested by diagnostic caller
        self.keep_events = False

    def note(self, stage, **fields):
        data = dict(stage=stage,rank=self.rt.rank,layer=self.layer,host_ns=time.monotonic_ns(),**fields)
        self.emit(data)

    def _agree(self, key):
        import torch.distributed as dist
        rt = self.rt
        digest = hashlib.sha256(json.dumps(key,sort_keys=True).encode()).digest()
        v = self.torch.tensor(list(digest), dtype=self.torch.uint8,device=rt.device)
        v_all = [self.torch.empty_like(v) for _ in range(rt.world)]
        dist.all_gather(v_all,v,group=rt.metadata)
        if not all(self.torch.equal(t,v) for t in v_all):
            raise RuntimeError("EP ranks disagree on prefetch transaction; none issued")

    def submit_prediction(self, proposal, *, weight_version=0):
        """All EP ranks call once. Single active batch, no eviction of valid residents."""
        r = self.rt
        if self.ticket is not None or self.actual_key is not None:
            raise RuntimeError("prior target call not finished")
        if int(proposal.target_layer) != self.layer or int(proposal.source_layer)+1 != self.layer:
            raise ValueError("adjacent-layer target mismatch")
        placements = proposal.placement
        rows = placements["replica_expert"].detach().cpu().tolist()
        counts = placements["slot_count"].detach().cpu().tolist()
        if len(rows) != r.world or len(counts)!=r.world:
            raise ValueError("unexpected global plan layout")
        # A string or integer only: object repr / GPU data pointers are not batch identity.
        if type(proposal.batch_key) not in (int,str):
            raise ValueError("canonical batch key must be str or int")
        batch=str(proposal.batch_key)
        v=int(weight_version)
        if r.cache.weight_version not in (None,v) and any(
                x>=0 for row in r.cache.residents for x in row):
            raise RuntimeError("cannot prefetch into bank with live stale-version residents")
        cand=[]
        for d,row in enumerate(rows):
            if len(counts[d]) != r.slots or len(row) != r.slots-r.home:
                raise ValueError("plan slot geometry")
            free=next((j+r.home for j,x in enumerate(r.cache.residents[d]) if x<0),None)
            if free is None:
                continue
            for j,e in enumerate(row):
                n=counts[d][r.home+j]
                if 0 <= e < r.home*r.world and e//r.home!=d and n>0 and e not in r.cache.residents[d]:
                    cand.append((-int(n), d, int(e), free))
        chosen=min(cand) if cand else None
        self._agree((batch,self.layer,v,r.cache.generation,chosen))
        if chosen is None:
            self.note("no_cold_candidate",batch=batch); return None
        _,d,e,s=chosen
        k=Key(batch,self.layer,v,r.cache.generation,d,s,e)
        # No cache commit, invalidation, or eviction here. Producer waits for any
        # previous use of the target bank on the real target runtime's stream.
        with self.dev.stream(r.weight_stream):
            r.weight_stream.wait_stream(r.stream)
            begin=self.dev.Event(enable_timing=True); done=self.dev.Event(enable_timing=True)
            begin.record(r.weight_stream)
            works=self.transfer_ops(((d,s,e),),r.weights,r.rank,r.metadata,r.home)
            # Work.wait orders MCCL's internal communication stream before done.
            # Do not use the event timestamp of mere enqueue as copy completion.
            for w in works:
                w.wait()
            done.record(r.weight_stream)
        self.ticket=(k,begin,done,works)
        self.note("spec_weight_submit",key=k.__dict__,src=e//r.home,dst=d,slot=s,expert=e,
                  source_global_bytes=self.payload if r.rank==e//r.home else 0,
                  local_projection_ops=len(works),device_completion_pending=not done.query())
        return k

    def before_real(self, update, *, batch, weight_version):
        """Only rearranges physical destinations. Never changes logical gate IDs/weights."""
        if self.ticket is None:
            return update
        r=self.rt;k,begin,done,works=self.ticket
        if (str(batch),self.layer,int(weight_version),r.cache.generation)!=(k.batch,k.layer,k.version,k.generation):
            raise RuntimeError("wrong batch/layer/weights/generation for predicted bank")
        if r.cache.residents[k.dst][k.slot-r.home]>=0:
            raise RuntimeError("speculative slot acquired by another writer")
        new,perm,hit=reroute_update(update,k,r.home,r.slots)
        if perm is not None:
            a,b=perm
            # Real current token positions, never previous-layer prediction positions.
            ids=r.routed
            r.routed=self.torch.where(ids==a,b,self.torch.where(ids==b,a,ids))
        # Even a miss may overwrite the reserved slot. All real transfers use
        # the same private weight stream in order; do not interrupt that stream.
        state="already_ready" if done.query() else "in_flight"
        self.actual_key=(k,hit)
        self.note("real_lookup",key=k.__dict__,result="hit" if hit else "miss",state=state,
                  swapped_physical_ids=perm,real_transfers=list(new.transfers) if new is not None else [],
                  same_ticket_real_submissions=0 if hit else None)
        return new

    def before_ffn(self):
        if self.ticket is None: return
        if self.actual_key is None: raise RuntimeError("consume without real route")
        k,begin,done,works=self.ticket
        # Always fence this write before any future use/eviction on the main
        # stream (also on a miss). Waiting is not submitting another P2P.
        self.rt.stream.wait_event(done)
        self.note("consumer_fence",key=k.__dict__,hit=self.actual_key[1])
        if self.keep_events: self.finished.append((k,begin,done,self.actual_key[1]))
        self.actual_key=self.ticket=None
