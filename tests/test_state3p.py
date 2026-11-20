# SPDX-License-Identifier: GPL-3.0-only
"""Node-only regression and metamorphic checks for the explicit 3P boundary."""
import os
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from epsilonjax import actions, features3p, scoring, shape3p, state, state3p
from epsilonjax.tokenizer import tokenize
from epsilonjax.variants import PRISM_3P, V760


def counts(tiles):
    return np.bincount(tiles, minlength=34).astype(np.int32)


def test_boundary_version_and_restricted_tiles():
    s = state.empty_state(variant=PRISM_3P)
    s['legal_count'] = np.int32(1)
    s['legal'][0] = (0, 0, 1, -1, 0)
    state.validate(s, variant=PRISM_3P)
    with pytest.raises(ValueError):
        state.validate(s, variant=V760)
    for key, value in (('schema_version', np.int32(1)), ('hand_red', np.array([True, False, False]))):
        with pytest.raises(ValueError):
            state3p.validate({**s, key: value})
    bad = s['hand'].copy(); bad[1] = 1
    with pytest.raises(ValueError):
        state3p.validate({**s, 'hand': bad})
    bad = s['legal'].copy(); bad[0, 0] = 1
    with pytest.raises(ValueError):
        state3p.validate({**s, 'legal': bad})


def test_new_resource_and_fifth_copy_north():
    table = shape3p.load_tables()
    assert len(table) == 11 and table[2].shape == (25,)
    assert table[2][4] != table[0][4]  # Four 1m cannot grow two man sequences.
    c = counts([9, 10, 11, 12, 13, 14, 24, 25, 26, 18, 18, 18, 30])
    result = jax.jit(shape3p.analyze)(c, 0, jnp.zeros(34, jnp.int32), jnp.ones(34, jnp.int32), nuki=3)
    assert int(result[0][0]) == 0
    assert not np.any(result[1]) and not np.any(result[2])
    ordinary = shape3p.analyze(c, 0, jnp.zeros(34, jnp.int32), jnp.ones(34, jnp.int32), nuki=0)
    assert bool(ordinary[2][30])
    np.testing.assert_array_equal(state3p.dora_from(jnp.array([0, 8, 29, 30, 33])), [8, 0, 30, 27, 31])


def test_north_dora_and_ura_only_in_declared_stance():
    c = counts([9, 10, 11, 12, 13, 14, 24, 25, 26, 18, 18, 18, 30, 30])
    melds = np.full((4, 5), -1, np.int32)
    dora = jnp.zeros(34, jnp.int32).at[30].set(2)
    ura = jnp.zeros(34, jnp.int32).at[30].set(1)
    f = jax.jit(lambda u: scoring.score_completed(c, melds, 30, dora, jnp.zeros(3, bool),
        27, 28, 1, nuki=1, ura_dora=u, variant=PRISM_3P))
    plain, hidden = np.asarray(f(jnp.zeros(34, jnp.int32))), np.asarray(f(ura))
    assert plain[0, 0, 0, 0] == 0  # Bonus han alone cannot enable ron.
    assert plain[0, 1, 0, 1] == 8
    assert plain[1, 1, 0, 1] == 9
    np.testing.assert_array_equal(plain[0], hidden[0])
    assert hidden[1, 1, 0, 1] == 12  # Held North plus the extracted North.


def test_tsumo_son_ron_honba_and_progression():
    np.testing.assert_array_equal(features3p.settle(8000, 1, 1, 0, 2), [-16200, 24400, -8200])
    np.testing.assert_array_equal(features3p.settle(8000, 0, 0, 0, 2), [32400, -16200, -16200])
    np.testing.assert_array_equal(features3p.settle(320, 1, 2, 0, 2), [0, 1700, -1700])
    r = np.zeros(15, np.int32); r[2] = 2; r[3] = 8
    assert not bool(features3p.finished(jnp.array([35000, 35000, 35000]), r, 1))
    assert bool(features3p.finished(jnp.array([35000, 35000, 35000]), r, 0))
    assert not bool(features3p.finished(jnp.array([50000, 30000, 25000]), r, 2))
    assert bool(features3p.finished(jnp.array([-1, 50000, 55001]), r, 2))
    r[3] = 5
    assert not bool(features3p.finished(jnp.array([0, 39999, 39000]), r, 0))
    r[1:3] = 2, 0
    np.testing.assert_array_equal(features3p.ranks(jnp.array([40000, 40000, 25000]), 2), [1, 0, 2])
    assert not bool(features3p.finished(jnp.array([40000, 40000, 25000]), r, 1))


def test_ring_wrap_suit_swap_and_external_vmap():
    directory = Path(os.environ.get('EPSILONJAX_3P_STATE_FIXTURES', Path(__file__).parent/'fixtures/prism3p-state'))
    manifest = directory/'corpus.json'
    paths = (sorted(directory/name for name in json.loads(manifest.read_text())['files'] if name.startswith('state-') and name.endswith('.npz'))
             if manifest.exists() else [])
    if not paths:
        if 'EPSILONJAX_3P_STATE_FIXTURES' in os.environ:
            pytest.fail('explicit stage 2 corpus is absent: '+str(directory))
        pytest.skip('stage 2 corpus must be exported on the node')
    s = None
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            rows = np.flatnonzero(f['STATE_event_count'] > 0)
            if len(rows):
                s = state3p.validate(state.from_fixture(f, int(rows[0]), variant=PRISM_3P))
                break
    if s is None:
        if json.loads(manifest.read_text()).get('complete', True):
            pytest.fail('complete stage 2 corpus has no nonempty history')
        pytest.skip('partial corpus has no nonempty history for the ring test')
    rotated = {**s, 'events': np.roll(s['events'], 37, axis=0), 'event_head': np.int32(37)}
    batch = jax.tree.map(lambda a, b: np.stack([a, b]), s, rotated)
    encode = jax.jit(jax.vmap(lambda x: tokenize(x, transitions=352, variant=PRISM_3P)))
    result = encode(batch)
    for key, values in result.items():
        np.testing.assert_array_equal(values[0], values[1], err_msg=key)
    # Pin/sou swap changes physical axes but every network input stays canonical.
    permutation = np.r_[np.arange(9), np.arange(18, 27), np.arange(9, 18), np.arange(27, 34)]
    swapped = {k: np.array(v) for k, v in s.items()}
    swapped['hand'] = s['hand'][permutation]
    swapped['hand_red'] = s['hand_red'][[0, 2, 1]]
    for key, columns in (('events', (2, 7)), ('melds', (1, 2)), ('legal', (1,))):
        for column in columns:
            v = swapped[key][..., column]
            swapped[key][..., column] = np.where(v >= 0, permutation[np.maximum(v, 0)], v)
    swapped['initial_indicator'][0] = permutation[s['initial_indicator'][0]]
    swapped['round'][10] = permutation[max(int(s['round'][10]), 0)] if s['round'][10] >= 0 else -1
    # Engine action IDs intentionally stay opaque; no ID is part of the network.
    batch = jax.tree.map(lambda a, b: np.stack([a, b]), s, swapped)
    result = encode(batch)
    for key, values in result.items():
        np.testing.assert_allclose(values[0], values[1], rtol=1e-6, atol=0, err_msg=key)


def test_played_twin_conversion_including_riichi():
    s = state3p.empty_state()
    s['legal_count'] = np.int32(5)
    s['legal'][:5] = [(0, 13, 1, -1, 10), (0, 13, 3, -1, 11),
                      (6, 13, 2, -1, 12), (6, 13, 4, -1, 13), (11, -1, 0, -1, 14)]
    convert = jax.jit(lambda a: actions.played_index(s, a, variant=PRISM_3P))
    assert [int(convert(i)) for i in range(5)] == [1, 1, 3, 3, 4]
