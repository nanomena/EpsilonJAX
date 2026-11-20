#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Node-only version-2 state -> all tensors -> decision qualification.

No game simulation. Every row must have independent Java state/probe provenance.
An absent/incomplete corpus fails; nothing is silently skipped.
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
REQUIRED = (
    'empty/drawn-north', 'one-event/held-north', 'two-nuki/replacement',
    'empty/kyushu', 'empty/tsumo', 'empty/red-and-normal-discard-twins',
    'response/pon', 'post-call-discard', 'nuki-response/ron/pass', 'chankan/ron/pass',
    'pon/red-and-plain', 'pon/red-post-call', 'two-north-rons/seat1', 'two-north-rons/seat2',
    'daiminkan/response', 'daiminkan/pending-kita', 'daiminkan/post-kita-replacement',
    'ippatsu/north-ron-before-pass', 'ippatsu/replacement-after-pass',
    'riichi/drawn-north/decline-tsumo', 'riichi/kita-persistent-furiten',
    'north-bonus/held-indicator-dora', 'north-bonus/extracted-indicator-dora',
    'pending-dora/kita-turn', 'pending-dora/north-ron-hidden',
    'pending-dora/revealed-before-replacement', 'eight-replacements/kan-4',
    'fifth-copy-north', 'restricted-man/shape-0', 'restricted-man/shape-1',
    'restricted-man/shape-2', 'near-haitei/before-kita', 'near-haitei/riichi-on-replacement',
    'pao/earlier-ankan/child-tsumo', 'pao/earlier-ankan/dealer-tsumo',
    'pao/earlier-ankan/child-split-ron', 'pao/earlier-ankan/dealer-split-ron',
    *(f'progression/round-{r}/case-{c}/winner-{w}' for r in (5, 8) for c in range(4) for w in (0, 2)),
)


def assert_tensors(actual, expected):
    import numpy as np
    from epsilonjax.variants import PRISM_3P
    stats = {}
    for name in PRISM_3P.schema['tensors']:
        a, b = np.asarray(actual[name]), np.asarray(expected[name])
        if name == 'ROW_COLUMN':
            b = b.copy(); b[[0, 2, 4]] = 0
        assert np.all(np.isfinite(a)), name + ': nonfinite'
        if name.endswith('_EXACT'):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=0, err_msg=name)
            rel = np.abs(a.astype(float)-b)/np.maximum(np.abs(b), 1e-30)
            stats[name] = dict(max_abs=float(np.max(np.abs(a-b), initial=0)),
                               max_rel=float(np.max(rel, initial=0)))
        else:
            np.testing.assert_array_equal(a, b, err_msg=name)
    for name in ('TOKEN_MASK', 'ACTION_MASK', 'TRANSITION_MASK'):
        np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)
    mask = np.asarray(actual['TOKEN_MASK'])
    pair = mask[:, None] & mask[None, :]
    np.testing.assert_array_equal(np.asarray(actual['RELATION_CODES'])[pair], expected['RELATION_CODES'][pair])
    np.testing.assert_allclose(actual['PRIOR'], expected['PRIOR'], rtol=1e-6, atol=0)
    return stats


def check_probes(host, row, s, h, compiled, seen):
    import jax.numpy as jnp
    import numpy as np
    from epsilonjax import actions
    from epsilonjax.variants import PRISM_3P
    layout = compiled['layout'](s)
    samples = 0
    for t in range(int(host['ROW_COLUMN'][row, 5])):
        a = int(layout['action'][t]); action = s['legal'][a]
        if action[0] in (7, 8, 10):
            continue
        c, red, meld = compiled['apply'](s, action)
        c, red, meld = map(np.array, (c, red, meld))
        if action[0] == 2:
            tile, selection = map(int, layout['call_discard'][t])
            if tile in (4, 13, 22) and (selection == 2 or c[tile] == 1):
                red[tile//9] = False
            c[tile] -= 1
        owned_red = red.copy()
        for m in meld:
            if m[0] >= 0 and m[4] > 0 and m[1] < 27:
                owned_red[m[1]//9] = True
        np.testing.assert_array_equal(c, host['PROBE_COUNTS'][row, t])
        np.testing.assert_array_equal(meld, host['PROBE_MELDS'][row, t])
        np.testing.assert_array_equal(owned_red, host['PROBE_RED'][row, t])
        nuki = int(np.asarray(h['nuki'])[0]) + int(action[0] == 11)
        assert nuki == host['PROBE_NUKI'][row, t]
        d, u, w, _, _ = compiled['analyze'](c, int((meld[:, 0] >= 0).sum()),
            compiled['fixed'](meld), h['unseen'], nuki=nuki)
        np.testing.assert_array_equal(u, host['PROBE_UKEIRE'][row, t])
        np.testing.assert_array_equal(w, host['PROBE_MASK'][row, t])
        width = 2 if np.any(meld[:, 0] >= 0) else 4
        np.testing.assert_array_equal(np.asarray(d)[:width], host['PROBE_DISTANCE'][row, t, :width])
        riichi = int(host['PROBE_RIICHI'][row, t])
        for tile in np.flatnonzero(w):
            key = (c.tobytes(), meld.tobytes(), owned_red.tobytes(), nuki, riichi, int(tile),
                   np.asarray(h['dora']).tobytes(), int(s['round'][2]), int(s['round'][3]))
            if key in seen:
                continue
            seen.add(key)
            actual = np.asarray(compiled['score'](jnp.asarray(c)+(jnp.arange(34) == tile), meld,
                tile, h['dora'], owned_red, 27+(-s['round'][2]) % 3, 27+s['round'][3]//3,
                riichi, nuki=nuki))
            expected = host['PROBE_SCORES'][row, t, tile]
            for stance in range(2 if riichi else 1):
                for red_win in range(2 if h['unseen_red'][tile] else 1):
                    np.testing.assert_array_equal(actual[stance, :, red_win], expected[stance, :, red_win],
                        err_msg=f'wait oracle row={row} transition={t} tile={tile} stance={stance} red={red_win}')
                    samples += 2
    return samples


def qualify(fixtures, params):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from epsilonjax import actions, features3p, scoring, shape3p, state3p
    from epsilonjax.batch import from_host
    from epsilonjax.model import forward_one
    from epsilonjax.state import from_fixture
    from epsilonjax.tokenizer import tokenize
    from epsilonjax.variants import PRISM_3P as variant
    from tools.check_parity_3p import COMMIT, WEIGHTS_SHA, check_transport

    encode = jax.jit(lambda s: tokenize(s, transitions=352, variant=variant))
    network = jax.jit(lambda p, b, bf16: forward_one(p, b, bf16=bf16, variant=variant), static_argnames=('bf16',))
    history = jax.jit(state3p.history)
    play = jax.jit(lambda s, a: actions.played_index(s, a, variant=variant))
    compiled = dict(apply=jax.jit(lambda s, a: actions.apply(s, a, variant=variant)),
        layout=jax.jit(lambda s: actions.layout(s, 352, variant=variant)),
        analyze=jax.jit(shape3p.analyze), fixed=jax.jit(lambda m: scoring.meld_counts(m).sum(0)),
        score=jax.jit(lambda *a, **kw: scoring.score_completed(*a, **kw, variant=variant)))
    report = dict(decisions=0, wait_score_samples=0, coverage={}, files=[], near_ties=[],
                  max_fp32_error=0., max_bf16_error=0., max_exact_relative_error=0.)
    origins, seen_scores, roles, kinds = set(), set(), set(), set()
    manifest = json.loads((fixtures/'corpus.json').read_text())
    assert manifest['commit'] == COMMIT and manifest['state_schema'] == 2
    for name, digest in manifest['files'].items():
        assert hashlib.sha256((fixtures/name).read_bytes()).hexdigest() == digest, name + ': corpus checksum'
    for name, digest in manifest['helper_sources'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name + ': re-export after helper changes'
    paths = sorted(fixtures/name for name in manifest['files'] if name.endswith('.npz'))
    assert paths, 'missing stage 2 state corpus'
    for path in paths:
        with np.load(path, allow_pickle=False) as host:
            metadata = json.loads(host['PROVENANCE'].tobytes())
            assert metadata['commit'] == COMMIT and metadata['weights_sha256'] == WEIGHTS_SHA
            assert metadata['state_schema'] == 2
            check_transport(host)
            expected = from_host(host, variant=variant, events=128, actions=32, transitions=352)
            report['files'].append(dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            for row, origin in enumerate(metadata['decisions']):
                name = origin['origin']
                if name in origins:
                    continue
                origins.add(name)
                s = state3p.validate(from_fixture(host, row, variant=variant))
                js = jax.tree.map(jnp.asarray, s)
                actual = encode(js)
                stats = assert_tensors(actual, {k: v[row] for k, v in expected.items()})
                report['max_exact_relative_error'] = max(report['max_exact_relative_error'], *(x['max_rel'] for x in stats.values()))
                h = history(js)
                report['wait_score_samples'] += check_probes(host, row, js, h, compiled, seen_scores)
                roles.update(map(int, np.asarray(actual['ACTION_COLUMN'])[:s['legal_count'], 3]))
                kinds.add(int(s['round'][0]))
                for bf16 in (False, True):
                    output = network(params, actual, bf16)
                    n, chosen = int(s['legal_count']), int(output.chosen)
                    reference = host['BF16_SCORES' if bf16 else 'SCORES'][row, :n]
                    values = np.asarray(output.scores)
                    assert np.all(np.isfinite(values)) and np.all(values[n:] == 0)
                    error = float(np.max(np.abs(values[:n]-reference)))
                    mode = 'bf16' if bf16 else 'fp32'
                    report['max_'+mode+'_error'] = max(report['max_'+mode+'_error'], error)
                    assert error <= (2e-2 if bf16 else 1e-4), f'{name}: {mode} scores {error}'
                    assert chosen == int(host['BF16_CHOSEN' if bf16 else 'CHOSEN'][row]), name + ': greedy'
                    assert int(play(js, chosen)) == int(host['BF16_PLAYED' if bf16 else 'PLAYED'][row]), name + ': played'
                    reps = np.unique(np.asarray(actual['ACTION_COLUMN'])[:n, 5])
                    ranked = np.sort(reference[reps])
                    if len(ranked) > 1 and ranked[-1]-ranked[-2] < 2e-3:
                        report['near_ties'].append(dict(scene=name, mode=mode, gap=float(ranked[-1]-ranked[-2])))
                report['decisions'] += 1
    assert roles == set(range(9)) and kinds == set(range(5)), (roles, kinds)
    assert report['decisions'] == manifest['decisions'] == 63
    for required in REQUIRED:
        matching = sorted(o for o in origins if o.startswith(required))
        assert matching, 'missing required constructed stratum: ' + required
        report['coverage'][required] = matching
    assert report['wait_score_samples'] > 0
    endings = json.loads((fixtures/'endings.json').read_text())
    assert len(endings) == 21
    for end in endings:
        if end['scene'].startswith('pao/') and '-tsumo-' in end['scene']:
            assert end['delta'][1] == (32400 if '/dealer-' in end['scene'] else 24400), end
        r = np.zeros(15, np.int32)
        r[2:5] = end['before_round'] % 3, end['before_round'], end['before_honba']
        after = jnp.array(end['before_scores']) + jnp.array(end['delta'])
        scores, kyoku, honba, deposits, over = features3p.next_round(after, r, end['dealer_outcome'], win=True)
        np.testing.assert_array_equal(scores, end['scores'])
        assert (int(kyoku), int(honba), bool(over), int(deposits)) == (end['round'], end['honba'], end['game_over'], 0), end
    report['endings'] = endings
    report['acceptance'] = dict(integer_code_mask_equality=True, bf16_writer_equality=True,
        exact_rtol=1e-6, exact_atol=0, fp32_atol=1e-4, bf16_atol=2e-2,
        greedy_agreement=True, played_agreement=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixtures', type=Path, required=True)
    p.add_argument('--weights', type=Path, default=ROOT/'build/prism-3p/epsilon-prism-3p-u3-v413/m0')
    p.add_argument('--platform', choices=('cpu', 'cuda', 'rocm'), default='cpu')
    p.add_argument('--report', type=Path, required=True)
    args = p.parse_args()
    os.environ['JAX_PLATFORMS'] = args.platform
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(key, '2')
    start = time.monotonic()
    report = dict(status='failed', stage=2)
    try:
        import jax
        from epsilonjax.variants import PRISM_3P
        from epsilonjax.weights import load
        from tools.check_parity_3p import WEIGHTS_SHA
        weight_file = args.weights
        if weight_file.is_dir():
            weight_file /= 'weights.bin' if (weight_file/'weights.bin').exists() else 'm0/weights.bin'
        assert hashlib.sha256(weight_file.read_bytes()).hexdigest() == WEIGHTS_SHA
        schema = json.loads((args.fixtures/'schema.json').read_text())
        assert all(schema[k] == v for k, v in PRISM_3P.schema.items())
        report.update(backend=jax.default_backend(), devices=list(map(str, jax.devices())),
                      jax_version=jax.__version__, dependencies=(args.fixtures/'dependencies.txt').read_text())
        report.update(qualify(args.fixtures, load(weight_file, variant=PRISM_3P)))
        report['status'] = 'passed'
    except Exception as exc:
        report['failure'] = f'{type(exc).__name__}: {exc}'
    report['elapsed_seconds'] = time.monotonic()-start
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
