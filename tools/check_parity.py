#!/usr/bin/env python3
# Checks PrismNetwork.java / Greedy.java, KoutaChan/Epsilon commit 6a3698f.
# Added 2026-11-16 by EpsilonJAX contributors for numerical reporting. GPL-3.0-only.
"""Report CPU parity and action agreement using the committed Java fixtures."""

import argparse
import json
import os
from pathlib import Path
import sys

# Keep this entry point small and low-priority even on large shared CPU hosts.
os.environ['JAX_PLATFORMS'] = 'cpu'
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '1'
if hasattr(os, 'sched_getaffinity'):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
if hasattr(os, 'nice'):
    os.nice(max(0, 19 - os.getpriority(os.PRIO_PROCESS, 0)))

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epsilonjax.batch import from_host
from epsilonjax.model import forward
from epsilonjax.weights import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', default=os.environ.get('EPSILONJAX_WEIGHTS',
                        '/var/tmp/epsilon-port/model/epsilon-prism-v760'))
    parser.add_argument('--fixtures', type=Path, default=Path(__file__).resolve().parents[1] / 'tests/fixtures')
    args = parser.parse_args()
    params = load(args.weights)
    compiled = jax.jit(forward, static_argnames=('bf16',))
    report = {'backend': jax.default_backend(), 'decisions': 0, 'actions': 0, 'fixtures': []}
    for path in sorted(args.fixtures.glob('*.npz')):
        with np.load(path, allow_pickle=False) as host:
            batch = from_host(host)
            row = {'file': path.name, 'decisions': len(host['ROW_COLUMN']), 'actions': len(host['ACTION_COLUMN'])}
            for bf16, mode in [(False, 'fp32'), (True, 'bf16')]:
                output = compiled(params, batch, bf16=bf16)
                reference = host['BF16_SCORES' if bf16 else 'SCORES']
                chosen = host['BF16_CHOSEN' if bf16 else 'CHOSEN']
                error = float(np.max(np.abs(np.asarray(output.scores) - reference)))
                agreement = int(np.sum(np.asarray(output.chosen) == chosen))
                row[mode] = {'max_abs_delta_s': error, 'argmax_agreement': agreement}
                if error > (2e-2 if bf16 else 1e-4) or agreement != row['decisions']:
                    raise AssertionError(f'{path.name} {mode} parity failed')
            report['decisions'] += row['decisions']
            report['actions'] += row['actions']
            report['fixtures'].append(row)
    if not report['fixtures']:
        raise ValueError('no exported fixtures found')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
