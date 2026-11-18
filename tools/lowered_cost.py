# SPDX-License-Identifier: GPL-3.0-only
"""Single-core CPU lowering/cost proxy; never compiles or executes inference."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
if hasattr(os, 'sched_setaffinity'):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})

import jax
import numpy as np
from epsilonjax.policy import decide
from epsilonjax.state import empty_state
from epsilonjax.weights import CHILDREN, SHAPES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--transitions', type=int, default=192)
    parser.add_argument('--stage', choices=('policy','layout','shape','scoring','ladder'), default='policy')
    parser.add_argument('--adaptive', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    params = {child: {} for child in CHILDREN[:-2]}
    for name, shape in SHAPES.items():
        child, parameter = name.split('.')
        if child in params:
            params[child][parameter] = jax.ShapeDtypeStruct(shape, np.float32)
    state = {name: jax.ShapeDtypeStruct((args.batch, *value.shape), value.dtype)
             for name, value in empty_state().items()}
    started = perf_counter()
    integer = lambda *dims:jax.ShapeDtypeStruct((args.batch,*dims),np.int32)
    boolean = lambda *dims:jax.ShapeDtypeStruct((args.batch,*dims),np.bool_)
    if args.stage == 'policy':
        if args.adaptive:
            from epsilonjax.policy import decide_batch
            lowered = jax.jit(decide_batch).lower(params,state,active=boolean())
        else:
            lowered = jax.jit(jax.vmap(lambda p,s:decide(p,s,transitions=args.transitions),in_axes=(None,0))).lower(params,state)
    elif args.stage == 'layout':
        from epsilonjax.actions import layout
        lowered = jax.jit(jax.vmap(lambda s:layout(s,0))).lower(state)
    elif args.stage == 'shape':
        from epsilonjax.shape import analyze
        lowered = jax.jit(jax.vmap(analyze)).lower(integer(34),integer(),integer(34),integer(34))
    elif args.stage == 'scoring':
        from epsilonjax.scoring import score_completed
        lowered = jax.jit(jax.vmap(score_completed)).lower(integer(34),integer(4,5),integer(),integer(34),boolean(3),integer(),integer(),integer())
    else:
        from epsilonjax.features import ladder
        lowered = jax.jit(jax.vmap(ladder)).lower(state)
    cost = lowered.cost_analysis()
    ir = lowered.compiler_ir(dialect='stablehlo').operation.get_asm(large_elements_limit=1)
    tensors = {}
    from epsilonjax.shape import load_tables
    from epsilonjax.scoring import _patterns
    lookup_shapes={tuple(array.shape) for array in (*load_tables(),*_patterns()) if array.size>10000}
    replicated={}
    for match in re.finditer(r'tensor<((?:[0-9]+x)*)([iuf][0-9]+)>', ir):
        dims = tuple(int(v) for v in match[1].split('x') if v)
        size = int(np.prod(dims, dtype=np.int64)) * max(1, (int(re.search(r'[0-9]+', match[2])[0]) + 7) // 8)
        if args.batch in dims or len(dims) > 1:
            tensors[match[0]] = size
        if any(len(dims)>len(shape) and dims[-len(shape):]==shape for shape in lookup_shapes):
            replicated[match[0]]=size
    report = dict(batch=args.batch, transitions=None if args.adaptive else args.transitions, stage=args.stage, adaptive=args.adaptive,jax=jax.__version__,
        lower_seconds=perf_counter()-started, compiled=False, cost=cost,
        per_decision={key:value/args.batch for key,value in cost.items()},
        stablehlo_characters=len(ir),
        ops={op:len(re.findall(r'\b'+re.escape(op)+r'\b',ir)) for op in ('stablehlo.while','stablehlo.gather','stablehlo.scatter','stablehlo.case')},
        largest_tensors=sorted(tensors.items(),key=lambda item:item[1],reverse=True)[:10],
        batched_lookup_tensors=sorted(replicated.items(),key=lambda item:item[1],reverse=True))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ('stage','batch','transitions','adaptive','lower_seconds','compiled','ops')}|
                     {'flops_per_decision':report['per_decision'].get('flops'),
                      'bytes_per_decision':report['per_decision'].get('bytes accessed'),
                      'largest_tensor':report['largest_tensors'][0]}),flush=True)


if __name__ == '__main__':
    main()
