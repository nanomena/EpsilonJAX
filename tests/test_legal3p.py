# SPDX-License-Identifier: GPL-3.0-only
"""Host-only legality qualification; no Java, JAX or model dependencies."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from epsilonjax.legal3p import legal_actions


def facts(tiles, *, kind=0, drawn=30, melds=()):
    r = np.zeros(15, np.int32)
    last = {0: 1, 1: 2, 2: 3, 3: 2, 4: 4}[kind]
    r[[0, 6, 8, 9, 10, 13]] = kind, 40, last, 0 if kind == 0 else 1, drawn, -1
    fixed = np.full((3, 4, 5), -1, np.int32)
    fixed[0, :len(melds)] = np.asarray(melds, np.int32).reshape(-1, 5)
    return dict(schema_version=np.int32(2), round=r, flags=np.array([True, False]),
        scores=np.full(3, 35000, np.int32), riichi=np.zeros(3, np.int32),
        ippatsu=np.zeros(3, bool), hand=np.bincount(tiles, minlength=34).astype(np.int32),
        hand_red=np.zeros(3, bool), initial_indicator=np.array([24, 0], np.int32),
        events=np.full((128, 10), -1, np.int32), event_head=np.int32(0),
        event_count=np.int32(0), melds=fixed)


def test_all_stored_java_decisions_in_exact_order():
    directory = Path(os.environ.get('EPSILONJAX_3P_STATE_FIXTURES', Path(__file__).parent/'fixtures/prism3p-state'))
    if not (directory/'corpus.json').exists():
        if 'EPSILONJAX_3P_STATE_FIXTURES' in os.environ:
            pytest.fail('explicit stage 2 corpus is absent: '+str(directory))
        pytest.skip('stage 2 corpus must be exported on the node')
    manifest = json.loads((directory/'corpus.json').read_text())
    origins = set()
    for name in sorted(manifest['files']):
        if not name.endswith('.npz'):
            continue
        with np.load(directory/name, allow_pickle=False) as host:
            metadata = json.loads(host['PROVENANCE'].tobytes())
            for row, origin in enumerate(metadata['decisions']):
                s = {k[6:]: host[k][row] for k in host.files
                     if k.startswith('STATE_') and k not in ('STATE_legal', 'STATE_legal_count')}
                saved = {k: v.copy() for k, v in s.items()}
                actual = legal_actions(s)
                expected = host['STATE_legal'][row, :int(host['STATE_legal_count'][row]), :4]
                assert actual.dtype == np.int32 and actual.ndim == 2 and actual.shape[1] == 4
                np.testing.assert_array_equal(actual, expected, err_msg=origin['origin'])
                for key in s:
                    np.testing.assert_array_equal(s[key], saved[key], err_msg=key)
                # Full history ring addressing must not alter legality.
                rotated = {**s, 'events': np.roll(s['events'], 37, axis=0),
                           'event_head': np.int32((int(s['event_head'])+37) % len(s['events']))}
                np.testing.assert_array_equal(legal_actions(rotated), expected, err_msg=origin['origin'])
                origins.add(origin['origin'])
    assert len(origins) == manifest['decisions'] == manifest.get('expected_decisions', 63)
    assert manifest.get('complete', True)


@pytest.mark.parametrize('tile,red,selections', [(13, True, [2, 1]), (22, True, [2, 1]), (30, False, [1])])
def test_response_call_order_red_consumption_and_north(tile, red, selections):
    s = facts([tile]*3+[9, 10, 11, 18, 19, 20, 27, 28, 29, 33], kind=1, drawn=tile)
    if red:
        s['hand_red'][tile//9] = True
    expected = [(2, tile, selection, -1) for selection in selections]
    expected += [(3, tile, 0, -1), (9, -1, 0, -1)]
    np.testing.assert_array_equal(legal_actions(s), expected)
    s['round'][6] = 0
    assert legal_actions(s).shape == (0, 4)  # no pass-only decision on the last discard


def test_bonus_only_is_not_a_yaku_but_houtei_and_chankan_are():
    s = facts([9, 9, 9, 12, 13, 14, 19, 20, 21, 25], kind=1, drawn=25,
              melds=[(1, 28, 28, 1, 0)])
    s['events'][0] = (7, 0, 30, 0, 0, 0, -1, -1, -1, -1)
    s['event_count'] = np.int32(1)
    assert legal_actions(s).shape == (0, 4)  # dora pair + nuki still has no yaku
    for kind, wall in ((1, 0), (2, 40)):
        s['round'][[0, 6, 13]] = kind, wall, 1
        s['round'][8] = 2 if kind == 1 else 3
        np.testing.assert_array_equal(legal_actions(s), [(8, -1, 0, -1), (9, -1, 0, -1)])


def test_ron_furiten_including_called_away_river_tile():
    s = facts([9, 9, 9, 12, 13, 14, 19, 20, 21, 25], kind=1, drawn=25,
              melds=[(1, 31, 31, 1, 0)])
    np.testing.assert_array_equal(legal_actions(s), [(8, -1, 0, -1), (9, -1, 0, -1)])
    s['round'][7] = 1
    assert legal_actions(s).shape == (0, 4)
    s['round'][7] = 0
    s['events'][0] = (0, 0, 25, 0, 0, 0, 2, -1, -1, -1)
    s['event_count'] = np.int32(1)
    assert legal_actions(s).shape == (0, 4)


def test_riichi_ankan_requires_unchanged_structural_waits():
    s = facts([9]*4+[10, 11, 12, 18, 19, 20, 24, 25, 26, 27], drawn=9)
    s['riichi'][0] = 1
    np.testing.assert_array_equal(legal_actions(s), [(4, 9, 0, -1), (0, 9, 3, -1)])
    # The pre-kan wait can use one 1p in a sequence, so kan changes waits.
    s['hand'] = np.bincount([9]*4+[10]*2+[11]*2+[18]*3+[27]*3, minlength=34).astype(np.int32)
    assert not np.any(legal_actions(s)[:, 0] == 4)


def test_four_kans_split_across_seats_disables_calls():
    s = facts([13]*3+[9, 10, 11, 18, 19, 20, 27, 28, 29, 33], kind=1, drawn=13)
    for seat, bases in ((1, (0, 8)), (2, (31, 32))):
        for slot, base in enumerate(bases):
            s['melds'][seat, slot] = (3, base, -1, -1, 0)
    assert legal_actions(s).shape == (0, 4)
