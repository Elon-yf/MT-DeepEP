"""CPU coordinate evidence must not turn aggregate L2 into a correctness pass."""
import ast
from pathlib import Path

import torch

SOURCE=Path(__file__).with_name('sglang_prefill.py')
TREE=ast.parse(SOURCE.read_text())
NODE=next(n for n in TREE.body if isinstance(n,ast.FunctionDef) and n.name=='parity_failure_details')
SCOPE={'torch':torch}
exec(compile(ast.Module(body=[NODE],type_ignores=[]),str(SOURCE),'exec'),SCOPE)


def test_localizes_isolated_token_column_even_with_small_global_l2():
    reference=torch.full((2048,16),1000.,dtype=torch.float32)
    actual=reference.clone();actual[1701,13]+=1
    ids=torch.tensor([0,1,2,3,16,17,18,19]).repeat(2048,1)
    gates=torch.full((2048,8),.125)
    result=SCOPE['parity_failure_details'](actual,reference,reference,ids,gates)
    assert result['relative_l2_float64'] < .015
    assert result['per_token_max_abs'][1701]==1
    assert result['per_token_different_columns'][1701]==1
    assert sum(result['per_token_different_columns'])==1
    assert result['largest_errors'][0]['row']==1701 and result['largest_errors'][0]['column']==13
    assert result['largest_errors'][0]['route_ids']==[0,1,2,3,16,17,18,19]


def test_zero_and_nonfinite_values_are_explicit():
    x=torch.zeros((3,4));ids=torch.zeros((3,8),dtype=torch.int64);weights=torch.ones((3,8))
    result=SCOPE['parity_failure_details'](x,x,x,ids,weights)
    assert result['per_token_max_abs']==[0,0,0] and not result['nonfinite_positions']
    y=x.clone();y[1,2]=float('nan')
    result=SCOPE['parity_failure_details'](y,x,x,ids,weights)
    assert result['nonfinite_positions']==[[1,2]]


def test_existing_residency_gate_keeps_limits_and_attaches_root_and_coordinates():
    functions=[n for n in ast.walk(TREE) if isinstance(n,ast.FunctionDef) and n.name=='checked_forward']
    assert len(functions)==1
    text=ast.get_source_segment(SOURCE.read_text(),functions[0])
    assert 'relative_l2 > 0.015' in text
    assert 'root_generation=root_generation' in text and 'batch_identity=batch_identity' in text
    assert 'token_diagnostics=parity_failure_details(' in text
    assert 'not_global_request_token' in text
