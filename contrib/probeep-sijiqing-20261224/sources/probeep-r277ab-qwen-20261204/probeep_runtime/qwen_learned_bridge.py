"""Opt-in, eager Qwen3-30B-A3B BF16 adjacent-layer prediction. No model or router mutation.

Runtime link: target.enable_prediction(target_layer); target.submit_prediction(proposal).
Cold and real placement never share a CountsPlanner. The pilot requires prequalified
source-row ownership and an already warmed target; it does not infer rank from expert ID.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import time

import torch


MODEL = 'Qwen/Qwen3-30B-A3B'
REV = 'ad44e777bcd18fa416d9da3bd8f70d33ebb85d39'
PROTOCOL = '34f97cc9ac62a02f900b8346d2b083fd16a1c15afd1de8527a0e3585e9d9dc08'
MANIFEST_SHA = '9e89ef57357546d87bb8323c41efd84aed76b101576b67b743b1a933d6730ff5'
H, E, K = 2048, 128, 8


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024*1024), b''):
            h.update(part)
    return h.hexdigest()


def layer_identity(target):
    if type(target) is not int or not 1 <= target <= 47:
        raise ValueError("requires target 1..47, source=target-1")
    return dict(model_id=MODEL, model_revision=REV, model_precision='bfloat16',
                phase='prefill', protocol_sha=PROTOCOL, input_layer=target-1,
                source_layer=target-1, target_layer=target)


def load_real_predictor(root, target, device):
    """Validate selected production artifact and architecture before binding a target."""
    ident = layer_identity(target)
    manifest = Path(__file__).with_name('learned-checkpoints.json')
    if sha(manifest) != MANIFEST_SHA:
        raise ValueError('unrecognized Qwen checkpoint index')
    rel = f'layer-{target:02d}/checkpoint.pt'
    ckpt = Path(root) / rel
    digest = json.loads(manifest.read_text())['files'][rel]
    if sha(ckpt) != digest:
        raise ValueError(f'wrong trained weight bytes: {rel}')
    obj = torch.load(ckpt, weights_only=True, map_location='cpu')
    if (obj['format'],obj['identity'],obj['config']['identity'],obj['hidden_size'],
        obj['expert_count'],obj['parameter_count'],obj['predictor_precision']) != (
        'promoe-learned-checkpoint-v1',ident,ident,H,E,2229376,'float32'):
        raise ValueError('wrong trained checkpoint identity/geometry')
    cfg = obj['config']
    if (cfg['hidden_width'],cfg['negative_slope'],cfg['dropout']) != (1024,0.01,0.5):
        raise ValueError('unexpected Learned predictor architecture')
    expect = {'0.weight':(1024,H),'0.bias':(1024,), '3.weight':(E,1024),'3.bias':(E,)}
    state = obj['state_dict']
    if set(state) != set(expect) or any(tuple(state[k].shape)!=s or state[k].dtype!=torch.float32 for k,s in expect.items()):
        raise ValueError('wrong learned checkpoint state_dict')
    # No initialized/random predictor exists on host or device. Use exactly the four
    # trained tensors. Eval LeakyReLU + Dropout(.5) is LeakyReLU + identity.
    return LearnedState(target, digest, tuple(state[k].to(device=device) for k in expect))


@dataclass(frozen=True)
class LearnedState:
    target: int
    checkpoint_sha256: str
    tensors: tuple

    @torch.inference_mode()
    def predict_top8(self, hidden):
        if hidden.ndim!=2 or hidden.shape[1]!=H or hidden.dtype!=torch.bfloat16 or hidden.device!=self.tensors[0].device:
            raise ValueError('requires actual unnormalized Qwen source-block BF16 residual [N,2048]')
        if hidden.shape[0]==0:
            return torch.empty((0,K),dtype=torch.long,device=hidden.device)
        # Exclude enclosing mixed-precision autocast where supported. Some MUSA stacks
        # have their own autocast context: verify BOTH linear outputs, never accept BF16 scores.
        from contextlib import nullcontext
        ctx = torch.autocast('cpu',enabled=False) if hidden.device.type=='cpu' else nullcontext()
        with ctx:
            w0,b0,w3,b3=self.tensors
            z=torch.nn.functional.linear(hidden.float(),w0,b0)
            if z.dtype!=torch.float32:
                raise RuntimeError('predictor first GEMM autocast; require FP32 predictor on this worker')
            scores=torch.nn.functional.linear(torch.nn.functional.leaky_relu(z,0.01),w3,b3)
        if scores.dtype!=torch.float32:
            raise RuntimeError('predictor output GEMM autocast; require FP32 predictor on this worker')
        if not torch.isfinite(scores).all().item():
            raise ValueError('non-finite predictor scores')
        # Frozen common.ranked_ids: descending score, lower expert ID first on ties.
        return torch.argsort(scores,dim=-1,descending=True,stable=True)[:,:K].contiguous()


@dataclass(frozen=True)
class QualifiedRows:
    """Rows proven to belong to this EP source before true dispatcher fanout, no padding.

    Keys are (request identity, absolute token position). Supply the full correspondence
    from ONE earlier qualifier on this same row layout (one batch/chunk, no DP reorder).
    A replicated input residual is legal only when its real gate source subset is known.
    """
    key: str
    rank: int
    total_input_rows: int
    indices: tuple
    token_keys: tuple

    @classmethod
    def from_maps(cls, *, key, rank, residual_keys, gate_keys_by_ep):
        if type(key) is not str or not key or not 0 <= rank < len(gate_keys_by_ep):
            raise ValueError('bad batch key or EP rank')
        def as_keys(seq):
            return tuple((str(k[0]),int(k[1])) for k in seq)
        all_groups=tuple(as_keys(seq) for seq in gate_keys_by_ep)
        owned=[key for rows in all_groups for key in rows]
        if len(set(owned))!=len(owned):
            raise ValueError('ambiguous/replicated gate-source rows across EP ranks; qualify a disjoint layout')
        indexed={}
        for i,k in enumerate(residual_keys):
            if k is None: continue  # proven padding
            k=as_keys([k])[0]
            if k in indexed: raise ValueError('duplicate key in residual')
            indexed[k]=i
        local=all_groups[rank]
        if any(k not in indexed for k in local):
            raise ValueError('EP source row missing from source block residual')
        return cls(key,rank,len(residual_keys),tuple(indexed[k] for k in local),local)


@dataclass(frozen=True)
class PredictionProposal:
    batch_key: str
    source_layer: int
    target_layer: int
    local_topk: torch.Tensor
    global_counts: torch.Tensor
    placement: dict


class PredictionBridge:
    """One preallocated native planner; one active target + source-row contract per batch."""
    def __init__(self, learned, target_runtime, *, source_capacity, metadata_group,
                 weight_version=0, emit=None):
        import torch.distributed as dist
        self.learned=learned
        self.target_runtime=target_runtime
        self.group=metadata_group
        self.emit=emit or (lambda row: print('QWEN_PREDICT '+json.dumps(row,sort_keys=True),flush=True))
        self.rank,self.world=dist.get_rank(metadata_group),dist.get_world_size(metadata_group)
        r=target_runtime; self.device=r.device
        cfg=r.planner_extension.get_planner_config()
        expect=(E,K,H,768,self.world,r.slots-r.home)
        if (tuple(cfg[k] for k in ('experts','topk','hidden','intermediate','world','replica_slots'))!=expect
             or r.home*self.world!=E or self.rank!=r.rank or self.world!=r.world
             or r.metadata is not metadata_group or r.planner is None
             or self.device!=learned.tensors[0].device or not 0<source_capacity<=cfg['max_tokens']):
            raise ValueError('unqualified model geometry/planner/group/capacity/weights')
        self.capacity=source_capacity
        ctor_template=torch.empty((source_capacity,K),device=self.device,dtype=torch.long)
        self.planner=r.planner_extension.CountsPlanner(ctor_template)
        if self.planner is r.planner: raise RuntimeError('predicted and real plans share state')
        self.weight_version=weight_version
        self.last_batch = None

    @torch.inference_mode()
    def submit(self, residual, rows):
        import torch.distributed as dist
        if rows.rank!=self.rank or residual.shape[0]!=rows.total_input_rows or len(rows.indices)>self.capacity:
            raise ValueError('actual block-entry row count/ownership differs from qualified layout')
        if rows.key == self.last_batch:
            raise RuntimeError("prediction already submitted for batch key")
        self.last_batch = rows.key
        select=torch.tensor(rows.indices,device=self.device,dtype=torch.long)
        # Make owned rows a fresh tensor at this point, before SGLang can mutate residual.
        local_topk=self.learned.predict_top8(residual.index_select(0,select))
        counts=torch.zeros(E,device=self.device,dtype=torch.int32)
        indices=local_topk.flatten()
        counts.scatter_add_(0,indices,torch.ones_like(indices,dtype=torch.int32))
        global_counts=torch.empty((self.world,E),device=self.device,dtype=torch.int32)
        dist.all_gather_into_tensor(global_counts.view(-1),counts,group=self.group)
        plan=dict(self.planner.plan_counts(global_counts,self.rank))
        needed={'replica_expert':(self.world,self.target_runtime.slots-self.target_runtime.home),
                'slot_count':(self.world,self.target_runtime.slots),
                'slot_expert':(self.world,self.target_runtime.slots)}
        if any(k not in plan or tuple(plan[k].shape)!=s or plan[k].device!=self.device for k,s in needed.items()):
            raise ValueError('native prediction placement output incompatible')
        prop=PredictionProposal(rows.key,self.learned.target-1,self.learned.target,local_topk,global_counts,plan)
        self.emit(dict(stage='predicted_placement',rank=self.rank,source=prop.source_layer,
                       target=prop.target_layer,batch=rows.key,tokens=len(rows.indices),
                       checkpoint_sha256=self.learned.checkpoint_sha256,host_ns=time.monotonic_ns()))
        # Target consumes borrowed plan synchronously; do not cache these tensors by reference.
        return self.target_runtime.submit_prediction(prop,weight_version=self.weight_version)

def install_one_batch(decoder_layer, *, bridge, forward_batch, rows):
    """Attach for a single previously qualified eager EXTEND. No change to gate/inputs/outputs.
    Returns a detach function; caller MUST detach and check it fired once. The target
    consumer must use the same canonical batch key; no local address is a cross-rank ID.
    """
    if decoder_layer.layer_id!=bridge.learned.target-1: raise ValueError('wrong source layer')
    if getattr(forward_batch.forward_mode,'name',None)!='EXTEND':
        raise ValueError('pilot restricted to eager pure EXTEND; excludes decode, mixed, idle and graph')
    comm=decoder_layer.layer_communicator
    name='prepare_attn_and_capture_last_layer_outputs'
    original=getattr(comm,name)
    if getattr(original,'_learned_adapter', False): raise RuntimeError('hook already installed')
    sentinel=object(); old_instance=vars(comm).get(name,sentinel)
    fired=[]
    def observe(*args,**kwargs):
        batch = kwargs.get('forward_batch', args[2] if len(args) > 2 else None)
        out=original(*args,**kwargs)
        if batch is forward_batch:
            if fired: raise RuntimeError('same source layer fired twice')
            fired.append(True)
            if not isinstance(out,tuple) or len(out)!=2 or out[1] is None:
                raise ValueError('communicator did not return full block-entry residual')
            bridge.submit(out[1],rows)
        return out
    observe._learned_adapter=True
    setattr(comm,name,observe)
    def detach(*, require_fired=True):
        if getattr(comm,name) is not observe:
            raise RuntimeError('another writer changed hook')
        if old_instance is sentinel: delattr(comm,name)
        else: setattr(comm,name,old_instance)
        if require_fired and len(fired)!=1:
            raise RuntimeError('expected source hook never ran; path not qualified')
    return detach
