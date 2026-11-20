#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Version-2 state -> all tensors -> decision qualification on the node.

No game simulation. Every row must have independent Java state/probe provenance.
Partial corpora are evaluated fully and reported as incomplete, never accepted.
--legal-only independently checks legal lists using only host NumPy.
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
from tools.check_parity_3p import COMMIT, NEAR_TIE_THRESHOLD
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
                   np.asarray(h['dora']).tobytes(), int(s['round'][2]), int(s['round'][3]), bool(h['unseen_red'][tile]))
            if key in seen:
                continue
            actual = np.asarray(compiled['score'](jnp.asarray(c)+(jnp.arange(34) == tile), meld,
                tile, h['dora'], owned_red, 27+(-s['round'][2]) % 3, 27+s['round'][3]//3,
                riichi, nuki=nuki))
            expected = host['PROBE_SCORES'][row, t, tile]
            for stance in range(2 if riichi else 1):
                for red_win in range(2 if h['unseen_red'][tile] else 1):
                    np.testing.assert_array_equal(actual[stance, :, red_win], expected[stance, :, red_win],
                        err_msg=f'wait oracle row={row} transition={t} tile={tile} stance={stance} red={red_win}')
                    samples += 2
            seen.add(key)
    return samples


def attempt(function):
    """A failed phase records evidence and leaves later phases/scenes runnable."""
    try:
        value = function()
        if isinstance(value, dict) and 'passed' in value:
            return value
        return dict(passed=True, result=value)
    except Exception as exc:
        return dict(passed=False, error=f'{type(exc).__name__}: {exc}')


def tensor_checks(actual, expected):
    import numpy as np
    from epsilonjax.variants import PRISM_3P
    checks = {}
    names = (*PRISM_3P.schema['tensors'], 'TOKEN_MASK', 'ACTION_MASK', 'TRANSITION_MASK', 'RELATION_CODES', 'PRIOR')
    for name in names:
        def compare():
            a, b = np.asarray(actual[name]), np.asarray(expected[name])
            if name == 'ROW_COLUMN':
                b = b.copy(); b[[0, 2, 4]] = 0
            if name == 'RELATION_CODES':
                mask = np.asarray(expected['TOKEN_MASK'])
                pair = mask[:, None] & mask[None, :]
                a, b = a[pair], b[pair]
            if a.shape != b.shape:
                raise AssertionError(f'{name}: shape {a.shape} != {b.shape}')
            finite = bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)))
            exact = name.endswith('_EXACT') or name == 'PRIOR'
            same = np.isclose(a, b, rtol=1e-6, atol=0) if exact else a == b
            diff = np.abs(a.astype(float)-b.astype(float))
            bad = np.argwhere(~same)[:8]
            return dict(passed=finite and bool(np.all(same)), finite=finite,
                elements=int(a.size), equal=int(np.sum(a == b)),
                max_abs=float(np.max(diff, initial=0)) if finite else None,
                max_rel=(float(np.max(diff/np.maximum(np.abs(b), 1e-30), initial=0)) if exact else 0.) if finite else None,
                examples=[dict(index=i.tolist(), actual=float(a[tuple(i)]) if np.isfinite(a[tuple(i)]) else None,
                               expected=float(b[tuple(i)]) if np.isfinite(b[tuple(i)]) else None) for i in bad])
        checks[name] = attempt(compare)
    return dict(passed=all(c['passed'] for c in checks.values()), tensors=checks)


def model_check(network, play, params, inputs, state, host, row, bf16):
    import numpy as np
    output = network(params, inputs, bf16)
    n = int(host['ROW_COLUMN'][row, 3]) if state is None else int(state['legal_count'])
    chosen = int(output.chosen)
    reference = host['BF16_SCORES' if bf16 else 'SCORES'][row, :n]
    values = np.asarray(output.scores)
    finite = bool(np.all(np.isfinite(values)) and np.all(np.isfinite(reference)))
    error = float(np.max(np.abs(values[:n]-reference))) if finite else None
    played = int(host['TWIN_PLAY_MAP'][row, chosen]) if state is None else int(play(state, chosen))
    expected_chosen = int(host['BF16_CHOSEN' if bf16 else 'CHOSEN'][row])
    expected_played = int(host['BF16_PLAYED' if bf16 else 'PLAYED'][row])
    tolerance = 2e-2 if bf16 else 1e-4
    padding = bool(np.all(values[n:] == 0))
    # Compare the two disputed actions in the Java FP32 scores, not the BF16
    # top-two margin (which can hide a large difference involving a third action).
    fp32 = np.asarray(host['SCORES'][row, :n])
    gap = float(abs(float(fp32[chosen])-float(fp32[expected_chosen]))) if np.all(np.isfinite(fp32)) else None
    raw_agreement, played_agreement = chosen == expected_chosen, played == expected_played
    mismatch = not (raw_agreement and played_agreement)
    # Rounding cannot excuse a broken tsumogiri converter, even on a near tie.
    twins = host['TWIN_PLAY_MAP'][row]
    twin_consistent = played == int(twins[chosen]) and expected_played == int(twins[expected_chosen])
    near_tie = mismatch and not raw_agreement and gap is not None and gap < NEAR_TIE_THRESHOLD
    rounding = bool(bf16 and near_tie and twin_consistent)
    return dict(passed=finite and error <= tolerance and padding and
                    ((raw_agreement and played_agreement) or rounding),
        finite=finite, max_abs_error=error, tolerance=tolerance, zero_padding=padding,
        chosen=chosen, java_chosen=expected_chosen, played=played, java_played=expected_played,
        action_agreement=raw_agreement, played_agreement=played_agreement,
        gap=gap, gap_precision='java_fp32', near_tie=near_tie,
        near_tie_threshold=NEAR_TIE_THRESHOLD, accepted_rounding=rounding,
        action=host['STATE_legal'][row, chosen, :4].tolist(),
        java_action=host['STATE_legal'][row, expected_chosen, :4].tolist())


def legal_check(host, row):
    """Compare independent facts-only legality with Java, including row order."""
    import numpy as np
    from epsilonjax.legal3p import legal_actions
    facts = {k[6:]: host[k][row] for k in host.files
             if k.startswith('STATE_') and k not in ('STATE_legal', 'STATE_legal_count')}
    actual = legal_actions(facts)
    expected = host['STATE_legal'][row, :int(host['STATE_legal_count'][row]), :4]
    contract = actual.dtype == np.int32 and actual.ndim == 2 and actual.shape[1] == 4
    passed = contract and np.array_equal(actual, expected)
    result = dict(passed=passed, actions=len(actual))
    if not passed:
        result.update(actual=actual.tolist(), expected=expected.tolist(), dtype=str(actual.dtype))
    return result


def qualify_legal(fixtures):
    """NumPy-only stored-corpus qualification; never imports JAX or weights."""
    import numpy as np
    manifest = json.loads((fixtures/'corpus.json').read_text())
    report = dict(mode='legal_only', decisions=0, files=[], scenes={}, global_errors=[],
                  corpus_complete=manifest.get('complete', True))
    if manifest.get('commit') != COMMIT or manifest.get('state_schema') != 2:
        report['global_errors'].append('wrong source commit/state schema')
    report['global_errors'].extend(manifest.get('global_errors', []))
    origins = set()
    for name in sorted(manifest['files']):
        if not name.endswith('.npz'):
            continue
        file_result = dict(file=name, passed=False)
        report['files'].append(file_result)
        try:
            path = fixtures/name
            file_result['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            assert file_result['sha256'] == manifest['files'][name], 'corpus checksum mismatch'
            with np.load(path, allow_pickle=False) as host:
                provenance = json.loads(host['PROVENANCE'].tobytes())
                assert provenance['commit'] == COMMIT and provenance['state_schema'] == 2
                file_result['passed'] = True
                for row, origin in enumerate(provenance['decisions']):
                    check = attempt(lambda: legal_check(host, row))
                    file_result['passed'] &= check['passed']  # also check duplicate exports
                    name_origin = origin['origin']
                    if name_origin in origins:
                        continue
                    origins.add(name_origin)
                    scene = report['scenes'].setdefault(origin.get('scene', name_origin), dict(rows=[]))
                    scene['rows'].append(dict(origin=name_origin, file=name, row=row,
                        passed=check['passed'], checks=dict(legal=check)))
        except Exception as exc:
            file_result.update(passed=False, error=f'{type(exc).__name__}: {exc}')
    report['decisions'] = len(origins)
    for scene in report['scenes'].values():
        scene['status'] = 'passed' if all(r['passed'] for r in scene['rows']) else 'failed'
    report['missing_strata'] = [s for s in REQUIRED if not any(o.startswith(s) for o in origins)]
    report['available_numeric_passed'] = bool(origins) and all(f['passed'] for f in report['files'])
    report['complete'] = (report['corpus_complete'] and not report['missing_strata'] and
        report['decisions'] == manifest.get('expected_decisions', 63) == manifest['decisions'])
    report['status'] = ('failed' if not report['available_numeric_passed'] or report['global_errors'] else
                        'passed' if report['complete'] else 'incomplete')
    report['accepted'] = report['status'] == 'passed'
    return report


def qualify(fixtures, params, *, checkpoint=None):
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
    report = dict(status='running', decisions=0, wait_score_samples=0, coverage={}, files=[], scenes={},
                  global_errors=[], near_ties=[], max_fp32_error=0., max_bf16_error=0., max_exact_relative_error=0.)
    manifest = json.loads((fixtures/'corpus.json').read_text())
    if manifest.get('commit') != COMMIT or manifest.get('state_schema') != 2:
        report['global_errors'].append('wrong source commit/state schema')
    report['corpus_complete'] = manifest.get('complete', True)
    report['global_errors'].extend(manifest.get('global_errors', []))
    for name, digest in manifest['helper_sources'].items():
        try:
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
                report['global_errors'].append(name+': re-export after helper changes')
        except OSError as exc:
            report['global_errors'].append(name+': '+str(exc))
    hashes = {}
    for name, digest in manifest['files'].items():
        try:
            hashes[name] = hashlib.sha256((fixtures/name).read_bytes()).hexdigest()
            if hashes[name] != digest:
                report['global_errors'].append(name+': corpus checksum mismatch')
        except OSError as exc:
            report['global_errors'].append(name+': '+str(exc))
    for scene in manifest.get('scene_results', []):
        report['scenes'][scene['scene']] = dict(status='pending', rows=[], files=scene.get('files', []),
            construction={k: scene[k] for k in ('status', 'phase', 'error', 'step_index', 'seat',
                'refused_choice', 'decision_kind', 'legal_actions', 'exported_rows') if k in scene},
            diagnostics='scenes.json')
    origins, seen_scores, roles, kinds = set(), set(), set(), set()
    paths = sorted(fixtures/name for name in manifest['files'] if name.endswith('.npz'))
    if not paths:
        report['global_errors'].append('no exported state decisions; inspect scenes.json')

    def save():
        if checkpoint is not None:
            checkpoint(report)

    for path in paths:
        file_result = dict(file=path.name, sha256=hashes.get(path.name), passed=False)
        report['files'].append(file_result)
        try:
            with np.load(path, allow_pickle=False) as host:
                metadata = json.loads(host['PROVENANCE'].tobytes())
                def provenance():
                    assert metadata['commit'] == COMMIT and metadata['weights_sha256'] == WEIGHTS_SHA
                    assert metadata['state_schema'] == 2
                    assert metadata['inputSchema'] == variant.schema['inputSchema']
                    assert metadata['headSchema'] == variant.head_schema
                file_result['provenance'] = attempt(provenance)
                file_result['transport'] = attempt(lambda: (check_transport(host), None)[1])
                file_result['passed'] = (hashes.get(path.name) == manifest['files'][path.name] and
                    file_result['provenance']['passed'] and file_result['transport']['passed'])
                expected = from_host(host, variant=variant, events=128, actions=32, transitions=352)
                for row, origin in enumerate(metadata['decisions']):
                    name = origin['origin']
                    if name in origins:
                        continue
                    origins.add(name)
                    scene_name = origin.get('scene', name)
                    scene = report['scenes'].setdefault(scene_name, dict(status='pending', rows=[], files=[]))
                    entry = dict(origin=name, file=path.name, row=row, step_index=origin.get('step_index'),
                                 kind=origin['kind'], passed=False, checks={})
                    scene['rows'].append(entry)
                    report['decisions'] += 1
                    checks = entry['checks']
                    checks['reference'] = dict(passed=file_result['passed'])
                    checks['legal'] = attempt(lambda: legal_check(host, row))
                    reference = {k: v[row] for k, v in expected.items()}
                    roles.update(map(int, reference['ACTION_COLUMN'][:int(host['ROW_COLUMN'][row, 3]), 3]))
                    kinds.add(int(host['ROW_COLUMN'][row, 6]))
                    # Transport independently checks this packed row and its twin map.
                    # A boundary validation failure must not hide model-forward evidence.
                    def record_near_tie(result, mode, source):
                        if result.get('near_tie'):
                            fields = ('chosen', 'java_chosen', 'played', 'java_played', 'action',
                                      'java_action', 'gap', 'gap_precision', 'near_tie_threshold',
                                      'accepted_rounding')
                            report['near_ties'].append(dict(scene=scene_name, origin=name, file=path.name,
                                row=row, mode=mode, source=source, **{k: result[k] for k in fields}))
                    for bf16, mode in ((False, 'fp32'), (True, 'bf16')):
                        result = attempt(lambda: model_check(network, play, params, reference, None, host, row, bf16))
                        checks['packed_'+mode] = result
                        record_near_tie(result, mode, 'packed')
                    state_result = attempt(lambda: state3p.validate(from_fixture(host, row, variant=variant)))
                    checks['state_validation'] = {k: v for k, v in state_result.items() if k != 'result'}
                    if not state_result['passed']:
                        entry['passed'] = False
                        save()
                        continue
                    js = jax.tree.map(jnp.asarray, state_result['result'])
                    encoded = attempt(lambda: encode(js))
                    checks['tokenize'] = {k: v for k, v in encoded.items() if k != 'result'}
                    if encoded['passed']:
                        actual = encoded['result']
                        checks['tensors'] = tensor_checks(actual, reference)
                        for stat in checks['tensors']['tensors'].values():
                            if stat.get('max_rel') is not None:
                                report['max_exact_relative_error'] = max(report['max_exact_relative_error'], stat['max_rel'])
                        for bf16, mode in ((False, 'fp32'), (True, 'bf16')):
                            result = attempt(lambda: model_check(network, play, params, actual, js, host, row, bf16))
                            checks['state_'+mode] = result
                            if result.get('max_abs_error') is not None:
                                report['max_'+mode+'_error'] = max(report['max_'+mode+'_error'], result['max_abs_error'])
                            record_near_tie(result, mode, 'state')
                    def probes():
                        tentative = seen_scores.copy()
                        count = check_probes(host, row, js, history(js), compiled, tentative)
                        seen_scores.update(tentative)
                        return count
                    checks['wait_probes'] = attempt(probes)
                    if checks['wait_probes']['passed']:
                        report['wait_score_samples'] += checks['wait_probes']['result']
                    entry['passed'] = all(c['passed'] for c in checks.values())
                    save()
        except Exception as exc:
            file_result['passed'] = False
            file_result['error'] = f'{type(exc).__name__}: {exc}'
            for scene in report['scenes'].values():
                if path.name in scene.get('files', []):
                    scene.setdefault('file_errors', []).append(file_result['error'])
        save()

    report['missing_strata'] = []
    for required in REQUIRED:
        matching = sorted(o for o in origins if o.startswith(required))
        report['coverage'][required] = matching
        if not matching:
            report['missing_strata'].append(required)
    report['roles'], report['kinds'] = sorted(roles), sorted(kinds)
    report['endings'] = []
    try:
        endings = json.loads((fixtures/'endings.json').read_text())
        for end in endings:
            def check_end():
                if end['scene'].startswith('pao/') and '-tsumo-' in end['scene']:
                    assert end['delta'][1] == (32400 if '/dealer-' in end['scene'] else 24400), end
                r = np.zeros(15, np.int32)
                r[2:5] = end['before_round'] % 3, end['before_round'], end['before_honba']
                after = jnp.array(end['before_scores']) + jnp.array(end['delta'])
                scores, kyoku, honba, deposits, over = features3p.next_round(after, r, end['dealer_outcome'], win=True)
                np.testing.assert_array_equal(scores, end['scores'])
                assert (int(kyoku), int(honba), bool(over), int(deposits)) == (end['round'], end['honba'], end['game_over'], 0), end
            result = dict(scene=end['scene'], **attempt(check_end))
            report['endings'].append(result)
            scene = report['scenes'].setdefault(end['scene'], dict(status='pending', rows=[], files=[]))
            scene.setdefault('ending_checks', []).append(result)
    except Exception as exc:
        report['global_errors'].append('endings: '+str(exc))

    rows = [r for s in report['scenes'].values() for r in s['rows']]
    report['available_numeric_passed'] = bool(rows) and all(r['passed'] for r in rows) and all(f['passed'] for f in report['files']) and all(e['passed'] for e in report['endings'])
    for scene in report['scenes'].values():
        built = scene.get('construction', {})
        failed = built.get('status') == 'failed' or scene.get('file_errors') or any(not r['passed'] for r in scene['rows']) or any(not e['passed'] for e in scene.get('ending_checks', []))
        scene['status'] = 'failed' if failed else 'passed' if scene['rows'] else 'not_exported'
    counts_complete = (report['decisions'] == manifest.get('expected_decisions', 63) == manifest['decisions'] and
        len(report['endings']) == manifest.get('expected_endings', 21) and
        (not manifest.get('scene_results') or len(report['scenes']) == manifest.get('expected_scenes', 40)))
    report['completeness'] = dict(corpus_declared_complete=report['corpus_complete'],
        exported_decisions=manifest['decisions'], evaluated_decisions=report['decisions'],
        expected_decisions=manifest.get('expected_decisions', 63), scenes=len(report['scenes']),
        expected_scenes=manifest.get('expected_scenes', 40), endings=len(report['endings']),
        expected_endings=manifest.get('expected_endings', 21), counts_complete=counts_complete)
    report['complete'] = (report['corpus_complete'] and counts_complete and not report['missing_strata'] and
        roles == set(range(9)) and kinds == set(range(5)) and bool(report['wait_score_samples']) and
        all(s['status'] == 'passed' for s in report['scenes'].values()))
    report['status'] = ('failed' if not report['available_numeric_passed'] or report['global_errors'] else
                        'passed' if report['complete'] else 'incomplete')
    report['accepted'] = report['status'] == 'passed'
    report['acceptance_criteria'] = dict(integer_code_mask_equality=True, bf16_writer_equality=True,
        exact_rtol=1e-6, exact_atol=0, fp32_atol=1e-4, bf16_atol=2e-2,
        independent_legal_equality=True, fp32_greedy_agreement=True, fp32_played_agreement=True,
        bf16_agreement_except_near_ties=True, near_tie_threshold=NEAR_TIE_THRESHOLD,
        near_tie_gap_precision='java_fp32', near_tie_comparison='strictly_less_than')
    save()
    return report


def print_summary(report):
    if report.get('mode') == 'legal_only':
        for name, scene in report.get('scenes', {}).items():
            print(f'{name:60} {scene["status"]:13} {len(scene["rows"]):4d}')
        print(f'status={report["status"]}; decisions={report.get("decisions", 0)}; '
              f'missing_strata={len(report.get("missing_strata", []))}')
        return
    print(f'{"scene":60} {"status":13} {"rows":>4} {"fp32 max":>12} {"bf16 max":>12}')
    for name, scene in report.get('scenes', {}).items():
        errors = {mode: [r['checks'].get('state_'+mode, {}).get('max_abs_error') for r in scene['rows']] for mode in ('fp32', 'bf16')}
        maxima = {mode: max((x for x in values if x is not None), default=None) for mode, values in errors.items()}
        display = {k: f'{v:.5g}' if v is not None else '-' for k, v in maxima.items()}
        print(f'{name:60} {scene["status"]:13} {len(scene["rows"]):4d} {display["fp32"]:>12} {display["bf16"]:>12}')
    print('status='+report['status']+'; available_numeric_passed='+str(report.get('available_numeric_passed'))+
          '; missing_strata='+str(len(report.get('missing_strata', []))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixtures', type=Path, required=True)
    p.add_argument('--weights', type=Path, default=ROOT/'build/prism-3p/epsilon-prism-3p-u3-v413/m0')
    p.add_argument('--platform', choices=('cpu', 'cuda', 'rocm'), default='cpu')
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--legal-only', action='store_true', help='check independent legal lists with NumPy; no JAX/weights')
    args = p.parse_args()
    os.environ['JAX_PLATFORMS'] = args.platform
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(key, '2')
    start = time.monotonic()
    report = dict(status='failed', stage=2, mode='legal_only' if args.legal_only else 'state_parity')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    def checkpoint(partial):
        report.update(partial)
        report['elapsed_seconds'] = time.monotonic()-start
        temporary = args.report.with_suffix(args.report.suffix+'.tmp')
        temporary.write_text(json.dumps(report, indent=2)+'\n')
        temporary.replace(args.report)
    try:
        if args.legal_only:
            checkpoint(qualify_legal(args.fixtures))
        else:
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
            checkpoint(qualify(args.fixtures, load(weight_file, variant=PRISM_3P), checkpoint=checkpoint))
    except Exception as exc:
        report['status'] = 'failed'
        report['failure'] = f'{type(exc).__name__}: {exc}'
    checkpoint(report)
    print_summary(report)
    print('Full report: '+str(args.report))
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
