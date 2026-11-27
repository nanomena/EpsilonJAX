# Tests HostBatch.java, RelationClass.java and PrismNetwork.java, Epsilon 6a3698f.
# Added 2026-11-16 by EpsilonJAX contributors for Java parity. GPL-3.0-only.
"""Use independently computed Java CPU fp32 scores stored beside raw inputs."""

from pathlib import Path
import json

import jax
import numpy as np
import pytest

from epsilonjax.batch import from_host, to_host
from epsilonjax.model import forward, forward_one, greedy
from epsilonjax.relations import codes
from epsilonjax.schema import SCHEMA

FIXTURES = sorted((Path(__file__).parent / 'fixtures').glob('*.npz'))
COMPILED = jax.jit(forward, static_argnames=('bf16',))


@pytest.mark.parametrize('path', FIXTURES, ids=lambda path: path.stem)
@pytest.mark.parametrize('bf16', [False, True], ids=['fp32', 'bf16'])
def test_network_parity(path, bf16, params):
    with np.load(path, allow_pickle=False) as host:
        batch = from_host(host)
        output = COMPILED(params, batch, bf16=bf16)
        reference = host['BF16_SCORES' if bf16 else 'SCORES']
        np.testing.assert_allclose(output.scores, reference, atol=2e-2 if bf16 else 1e-4, rtol=0)
        np.testing.assert_array_equal(output.chosen, host['BF16_CHOSEN' if bf16 else 'CHOSEN'])
        print(f'{path.stem} bf16={bf16} max |delta s|={np.max(np.abs(output.scores - reference)):.9g}'
              f' argmax={len(output.chosen)}/{len(output.chosen)}')


@pytest.mark.parametrize('path', FIXTURES, ids=lambda path: path.stem)
def test_integer_fields_codes_and_raw_bytes(path):
    with np.load(path, allow_pickle=False) as host:
        batch = from_host(host)
        restored = to_host(batch)
        for name, spec in SCHEMA['tensors'].items():
            np.testing.assert_array_equal(restored[name], host[name], err_msg=name)
            if spec['element'] == 'BF16':
                raw = (restored[name].astype('<f4').view('<u4') >> 16).astype('<u2').tobytes()
            else:
                dtype = {'U8': 'u1', 'FP32': '<f4', 'I32': '<i4'}[spec['element']]
                raw = restored[name].astype(dtype).tobytes()
            assert raw == host['RAW_' + name].tobytes(), name
        np.testing.assert_array_equal(batch['TOKEN_MASK'], host['TOKEN_MASK'])
        np.testing.assert_array_equal(batch['RELATION_CODES'], host['RELATION_CODES'])
        recomputed = jax.jit(jax.vmap(codes, in_axes=(0, None)))(batch['RELATION'], host['TILE_RELATIONS'])
        np.testing.assert_array_equal(recomputed, host['RELATION_CODES'])


def test_static_buckets_vmap_and_bf16(params):
    with np.load(FIXTURES[0], allow_pickle=False) as host:
        batch = from_host(host, events=112, transitions=32, actions=32)
        output = COMPILED(params, batch)
        width = host['SCORES'].shape[1]
        np.testing.assert_allclose(output.scores[:, :width], host['SCORES'], atol=1e-4, rtol=0)
        np.testing.assert_array_equal(output.chosen, host['CHOSEN'])
        assert np.all(np.asarray(output.scores)[~batch['ACTION_MASK']] == 0)
        one = jax.tree.map(lambda value: value[0], batch)
        eager = forward_one(params, one)
        # Eager/JIT-vmap fusion and FP32 reduction order can differ by a few ulps.
        # Budget 4*eps relative (4-8 ulps): at |s|=7.89, one ulp is 2**-21,
        # so the relative allowance is 3.76e-6, covering the 1.9e-6 CPU delta.
        # Retain the absolute floor for scores near zero.
        np.testing.assert_allclose(eager.scores, output.scores[0], atol=1e-6,
                                   rtol=4 * np.finfo(np.float32).eps)
        assert eager.chosen == output.chosen[0]
        bf16 = COMPILED(params, batch, bf16=True)
        assert bf16.scores.dtype == np.float32
        assert np.all(np.isfinite(bf16.scores))
        np.testing.assert_allclose(bf16.scores[:, :width], host['BF16_SCORES'], atol=2e-2, rtol=0)


def test_fixture_coverage():
    roles, kinds = set(), set()
    has_twins = has_multi_transition = has_padding = has_no_events = False
    decisions = 0
    for path in FIXTURES:
        with np.load(path, allow_pickle=False) as host:
            columns, rows = host['ACTION_COLUMN'], host['ROW_COLUMN']
            roles.update(columns[:, 3].tolist())
            kinds.update(rows[:, 6].tolist())
            has_twins |= bool(np.any(columns[:, 2] == 0))
            has_multi_transition |= bool(np.any(columns[:, 2] > 1))
            has_padding |= bool(np.any(host['TOKEN_MASK'] == 0))
            has_no_events |= bool(np.any(rows[:, 1] == 0))
            decisions += len(rows)
            metadata = json.loads(host['PROVENANCE'].tobytes())
            assert metadata['commit'] == '6a3698f'
            assert metadata['precision'] == 'CPU FLOAT32 eager'
    assert roles == set(range(8))
    assert {0, 1, 3} <= kinds  # TURN, RESPONSE, POST_CALL_DAHAI
    assert has_twins and has_multi_transition and has_padding and has_no_events
    assert decisions == 24


def test_greedy_exact_ties_and_nan():
    choose = jax.jit(greedy)
    mask = np.array([True, True, True, False])
    scores = np.array([1, 1, 1, 9], np.float32)
    assert choose(scores, np.array([0.1, 0.4, 0.4, 1]), mask) == 1
    assert choose(scores, np.ones(4), mask) == 0
    assert choose(np.array([np.nan, 3, 4, 9]), np.ones(4), mask) == 0
    assert choose(np.array([1, np.nan, 2, 9]), np.ones(4), mask) == 2


def test_bucket_cannot_truncate():
    with np.load(FIXTURES[0], allow_pickle=False) as host:
        with pytest.raises(ValueError, match='capacity truncates'):
            from_host(host, actions=1)


def test_zero_event_bucket(params):
    with np.load(FIXTURES[0], allow_pickle=False) as host:
        # Slice a genuine zero-event Java row through the existing dense entry point.
        batch = from_host(host)
        row = jax.tree.map(lambda value: value[0], batch)
        assert row['ROW_COLUMN'][1] == 0
        row['EVENT_CATEGORY'] = row['EVENT_CATEGORY'][:0]
        row['EVENT_SCALAR'] = row['EVENT_SCALAR'][:0]
        row['RELATION'] = row['RELATION'][:39]
        row['TOKEN_MASK'] = row['TOKEN_MASK'][:39]
        row['RELATION_CODES'] = row['RELATION_CODES'][:39, :39]
        output = jax.jit(forward_one)(params, row)
        np.testing.assert_allclose(output.scores, host['SCORES'][0], atol=1e-4, rtol=0)
        assert output.chosen == host['CHOSEN'][0]
