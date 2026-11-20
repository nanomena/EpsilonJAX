#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Node-only 3P forward qualification using independently exported Java inputs.

Does not generate features or run games. --platform is explicit (CPU by default).
Failure to find fixtures is an error, never a skipped/successful qualification.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
COMMIT = 'c3b4683dcc6c3dee29177c9f6e57f536078446d8'
WEIGHTS_SHA = '2429cd9eea9a6808728877a3afda7ef03da3767d6dc440feab23c7bfdcdb9b18'
# Documented in notes/prism-3p-stage1.md; stage 2 uses the same threshold.
NEAR_TIE_THRESHOLD = 2e-3


def check_transport(host):
    import jax
    import numpy as np
    from epsilonjax.batch import from_host, to_host
    from epsilonjax.relations import codes, tile_relations
    from epsilonjax.variants import PRISM_3P as variant

    batch = from_host(host, variant=variant)
    restored = to_host(batch, variant=variant)
    for name, spec in variant.schema['tensors'].items():
        np.testing.assert_array_equal(restored[name], host[name], err_msg=name)
        if spec['element'] == 'BF16':
            raw = (restored[name].astype('<f4').view('<u4') >> 16).astype('<u2').tobytes()
        else:
            raw = restored[name].astype({'U8': 'u1', 'FP32': '<f4', 'I32': '<i4'}[spec['element']]).tobytes()
        assert raw == host['RAW_' + name].tobytes(), 'raw bytes: ' + name
    for name in ('TOKEN_MASK', 'ACTION_MASK', 'TRANSITION_MASK', 'RELATION_CODES'):
        np.testing.assert_array_equal(batch[name], host[name], err_msg=name)
    relations = tile_relations(variant=variant)
    np.testing.assert_array_equal(relations.reshape(-1), host['TILE_RELATIONS'].reshape(-1))
    recomputed = jax.jit(jax.vmap(lambda attr: codes(attr, relations, variant=variant)))(batch['RELATION'])
    np.testing.assert_array_equal(recomputed, host['RELATION_CODES'])
    # Independently derive the played-index map from representative groups and
    # Java's physical tsumogiri flag, without reusing Java's TwinDiscard map.
    played_map = np.full(host['TWIN_PLAY_MAP'].shape, -1, np.int32)
    for r, row in enumerate(host['ROW_COLUMN']):
        n = row[3]
        columns = batch['ACTION_COLUMN'][r, :n]
        for a in range(n):
            played_map[r, a] = a
            if columns[a, 3] in (0, 1):
                twins = np.flatnonzero((columns[:, 5] == columns[a, 5]) & host['TSUMOGIRI'][r, :n].astype(bool))
                if len(twins):
                    assert len(twins) == 1
                    played_map[r, a] = twins[0]
    np.testing.assert_array_equal(played_map, host['TWIN_PLAY_MAP'])
    assert np.all(np.isfinite(batch['PRIOR']))
    assert np.all(batch['PRIOR'][batch['ACTION_MASK']] > 0)
    np.testing.assert_allclose(batch['PRIOR'].sum(1), 1, atol=2e-7, rtol=0)
    return batch, played_map


def check_fixture(host, params, compiled, *, padded=False):
    import numpy as np
    from epsilonjax.batch import from_host
    from epsilonjax.variants import PRISM_3P as variant

    batch, played_map = check_transport(host)
    if padded:
        batch = from_host(host, variant=variant, events=variant.event_capacity,
                          transitions=int(host['ROW_COLUMN'][:, 5].max()) + 5, actions=32)
    metadata = json.loads(host['PROVENANCE'].tobytes())
    assert metadata['commit'] == COMMIT and metadata['weights_sha256'] == WEIGHTS_SHA
    assert metadata['inputSchema'] == variant.schema['inputSchema']
    assert metadata['headSchema'] == variant.head_schema
    result = {'rows': len(host['ROW_COLUMN']), 'padded': padded, 'near_ties': [],
              'transport': dict(raw_bytes_exact=True, fields_exact=True, masks_exact=True,
                                tile_relations_exact=True, relation_codes_exact=True,
                                exact_feature_relative_error=0.0, twin_map_exact=True)}
    for bf16, mode in ((False, 'fp32'), (True, 'bf16')):
        output = compiled(params, batch, bf16=bf16)
        scores, chosen = np.asarray(output.scores), np.asarray(output.chosen)
        reference = host['BF16_SCORES' if bf16 else 'SCORES']
        expected_chosen = host['BF16_CHOSEN' if bf16 else 'CHOSEN']
        expected_played = host['BF16_PLAYED' if bf16 else 'PLAYED']
        finite = bool(np.all(np.isfinite(scores)) and np.all(np.isfinite(reference)))
        error = float(np.max(np.abs(scores[:, :reference.shape[1]] - reference))) if finite else None
        agreement = bool(np.array_equal(chosen, expected_chosen))
        played_agreement = bool(np.array_equal(played_map[np.arange(len(chosen)), chosen], expected_played))
        zero_padding = bool(np.all(scores[~batch['ACTION_MASK']] == 0))
        limit = 2e-2 if bf16 else 1e-4
        result[mode] = dict(max_abs_error=error, tolerance=limit, finite=finite,
                            action_agreement=agreement, played_agreement=played_agreement,
                            zero_padding=zero_padding,
                            passed=finite and error <= limit and agreement and played_agreement and zero_padding)
        for r, row in enumerate(host['ROW_COLUMN']):
            # Exclude identical tedashi/tsumogiri twins when reporting the margin.
            representatives = np.unique(batch['ACTION_COLUMN'][r, :row[3], 5])
            ranked = np.sort(reference[r, representatives])
            gap = float(ranked[-1] - ranked[-2]) if len(ranked) > 1 else None
            if gap is not None and gap < NEAR_TIE_THRESHOLD:
                result['near_ties'].append(dict(mode=mode, row=r, gap=gap,
                    origin=metadata['decisions'][r]['origin'], chosen=int(chosen[r]),
                    java_chosen=int(expected_chosen[r])))
    result['passed'] = result['fp32']['passed'] and result['bf16']['passed']
    return result


def check_coverage(fixtures):
    import numpy as np
    roles, kinds = set(), set()
    flags = dict(empty=False, zero_event_batch=False, padded=False, twins=False, multiple_transitions=False)
    for path in fixtures:
        with np.load(path, allow_pickle=False) as host:
            rows, columns = host['ROW_COLUMN'], host['ACTION_COLUMN']
            roles.update(map(int, columns[:, 3])); kinds.update(map(int, rows[:, 6]))
            flags['empty'] |= bool(np.any(rows[:, 1] == 0))
            flags['zero_event_batch'] |= bool(np.all(rows[:, 1] == 0))
            flags['padded'] |= bool(np.any(host['TOKEN_MASK'] == 0))
            flags['twins'] |= bool(np.any(columns[:, 2] == 0))
            flags['multiple_transitions'] |= bool(np.any(columns[:, 2] > 1))
    assert roles == set(range(9)), roles
    assert kinds == set(range(5)), kinds
    assert all(flags.values()), flags
    return dict(roles=sorted(roles), kinds=sorted(kinds), **flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=ROOT / 'build/prism-3p/epsilon-prism-3p-u3-v413/m0')
    parser.add_argument('--fixtures', type=Path, required=True)
    parser.add_argument('--platform', choices=('cpu', 'cuda', 'rocm'), default='cpu')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    os.environ['JAX_PLATFORMS'] = args.platform
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(name, '2')
    import jax
    import numpy as np
    from epsilonjax.model import forward
    from epsilonjax.variants import PRISM_3P as variant
    from epsilonjax.weights import load

    start = time.monotonic()
    report = dict(status='failed', commit=COMMIT, platform=args.platform,
                  backend=jax.default_backend(), devices=[str(d) for d in jax.devices()],
                  jax_version=jax.__version__, weights_sha256=WEIGHTS_SHA, fixtures=[])
    try:
        weights = args.weights
        if weights.is_dir():
            weights /= 'weights.bin' if (weights / 'weights.bin').exists() else 'm0/weights.bin'
        assert hashlib.sha256(weights.read_bytes()).hexdigest() == WEIGHTS_SHA, 'wrong v413 weights'
        params = load(weights, variant=variant)
        exported = json.loads((args.fixtures / 'schema.json').read_text())
        for key, spec in variant.schema.items():
            assert exported[key] == spec, 'schema: ' + key
        assert exported['headSchema'] == variant.head_schema
        dependencies = args.fixtures / 'dependencies.txt'
        report['dependencies'] = dependencies.read_text()
        fixtures = [args.fixtures / name for name in ('empty.npz', 'constructed.npz')]
        report['coverage'] = check_coverage(fixtures)
        compiled = jax.jit(lambda p, b, *, bf16=False: forward(p, b, bf16=bf16, variant=variant),
                           static_argnames=('bf16',))
        for path in fixtures:
            with np.load(path, allow_pickle=False) as host:
                report['fixtures'].append(dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    checks=[check_fixture(host, params, compiled, padded=padded) for padded in (False, True)]))
        passed = all(c['passed'] for f in report['fixtures'] for c in f['checks'])
        report['status'] = 'passed' if passed else 'failed'
    except Exception as exc:
        report['failure'] = f'{type(exc).__name__}: {exc}'
    report['elapsed_seconds'] = time.monotonic() - start
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
