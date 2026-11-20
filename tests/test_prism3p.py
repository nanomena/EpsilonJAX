# SPDX-License-Identifier: GPL-3.0-only
"""Node-only tests. Reference fixtures come from tools/java/export_3p.sh.

Set EPSILONJAX_3P_FIXTURES to require exported fixtures (missing files then fail).
Without that setting reference-dependent tests skip until the node export exists.
"""
import json
import os
from pathlib import Path
import struct

import jax
import numpy as np
import pytest

from epsilonjax.batch import from_host
from epsilonjax.model import forward, forward_one, greedy, value_head
from epsilonjax.shapes3p import SHAPES_3P
from epsilonjax.variants import PRISM_3P as V, V760
from epsilonjax.weights import SHAPES, load
from tools.check_parity_3p import check_coverage, check_fixture

ROOT = Path(__file__).resolve().parents[1]
COMPILED = jax.jit(lambda p, b, *, bf16=False: forward(p, b, bf16=bf16, variant=V),
                   static_argnames=('bf16',))


@pytest.fixture(scope='module')
def prism_weights():
    path = Path(os.environ.get('EPSILONJAX_3P_WEIGHTS',
        ROOT / 'build/prism-3p/epsilon-prism-3p-u3-v413/m0/weights.bin'))
    if not path.exists() and 'EPSILONJAX_3P_WEIGHTS' not in os.environ:
        pytest.skip('3P weights are external; export_3p.sh downloads the pinned release')
    return path


@pytest.fixture(scope='module')
def prism_params(prism_weights):
    return load(prism_weights, variant=V)


@pytest.fixture(scope='module')
def fixtures():
    path = Path(os.environ.get('EPSILONJAX_3P_FIXTURES', ROOT / 'tests/fixtures/prism3p'))
    required = ('schema.json', 'empty.npz', 'constructed.npz', 'dependencies.txt')
    if 'EPSILONJAX_3P_FIXTURES' not in os.environ and not all((path / n).exists() for n in required):
        pytest.skip('run tools/java/export_3p.sh on a Linux node first')
    assert all((path / n).is_file() for n in required), 'incomplete explicitly requested 3P corpus'
    return path


def test_manifest_and_inference_tree(prism_params):
    assert len(SHAPES_3P) == V.tensors == 116
    assert sum(int(np.prod(s)) for s in SHAPES_3P.values()) == V.parameters == 4_885_999
    assert sum(len(p) for p in prism_params.values()) == V.inference_tensors == 98
    assert sum(v.size for p in prism_params.values() for v in p.values()) == V.inference_parameters == 4_713_134
    assert tuple(prism_params) == V.children[:-2]
    assert len(SHAPES) == 84 and V760.parameters == 1_939_604
    for child, params in prism_params.items():
        for name, value in params.items():
            assert value.shape == SHAPES_3P[child + '.' + name]
            assert value.dtype == np.float32


def test_strict_stream_and_variant(prism_weights, tmp_path):
    data = prism_weights.read_bytes()
    with pytest.raises(ValueError, match='v760'):
        load(prism_weights)  # Never infer 3P from model.json.
    bare = tmp_path / 'weights.bin'
    bare.write_bytes(data)
    with pytest.raises(ValueError):
        load(bare, variant=V760)  # Nor from the binary stream without metadata.
    bare.write_bytes(data[:-1])
    with pytest.raises(ValueError, match='truncated'):
        load(bare, variant=V)
    for shape, name in [((140, 16), 'stateEmbedding.tableG'), ((57, 128), 'outcome.output')]:
        corrupt = bytearray(data)
        offset = corrupt.index(struct.pack('>iqq', 2, *shape))
        struct.pack_into('>q', corrupt, offset + 4, shape[0] - 1)
        bare.write_bytes(corrupt)
        with pytest.raises(ValueError, match='wrong shape for ' + name):
            load(bare, variant=V)
    bare.write_bytes(data + b'\x01\x00\x00\x00\x00')
    with pytest.raises(ValueError, match='too many DJL blocks'):
        load(bare, variant=V)
    bare.write_bytes(data)
    for key, bad in [('architecture', 'epsilon-prism-v2'), ('inputSchema', V760.schema['inputSchema']),
                     ('headSchema', V760.head_schema), ('shape', V760.shape)]:
        metadata = dict(V.metadata, **{key: bad})
        bare.with_name('model.json').write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match='3p-v413'):
            load(bare, variant=V)
    with pytest.raises(ValueError, match='explicitly'):
        load(prism_weights, variant='3p')


def test_reject_v760_stream(tmp_path):
    # Check the opposite direction without requiring the external v760 asset.
    # A full v760 header/zero-payload stream uses its original strict manifest.
    from epsilonjax.weights import CHILDREN
    def utf(s):
        b = s.encode('ascii')
        return struct.pack('>H', len(b)) + b
    stream = bytearray(struct.pack('>Bi', 1, 0))
    for child in CHILDREN:
        stream += struct.pack('>Bi', 1, 0)
        for name, shape in SHAPES.items():
            if not name.startswith(child + '.'):
                continue
            size = 4 * int(np.prod(shape))
            stream += struct.pack('>HB', ord('P'), 1) + utf(name.split('.')[1]) + utf('NDAR')
            stream += struct.pack('>iB', 3, 0) + utf('DENSE') + utf('FLOAT32')
            stream += struct.pack('>i' + 'q' * len(shape), len(shape), *shape)
            stream += struct.pack('>iBi', 0, ord('<'), size) + bytes(size)
    bare = tmp_path / 'v760.bin'
    bare.write_bytes(stream)
    load(bare, variant=V760)
    with pytest.raises(ValueError, match='wrong shape'):
        load(bare, variant=V)


def test_exported_schema_and_coverage(fixtures):
    schema = json.loads((fixtures / 'schema.json').read_text())
    for key, spec in V.schema.items():
        assert schema[key] == spec
    assert schema['headSchema'] == V.head_schema
    check_coverage([fixtures / 'empty.npz', fixtures / 'constructed.npz'])


@pytest.mark.parametrize('name', ['empty.npz', 'constructed.npz'])
@pytest.mark.parametrize('padded', [False, True])
def test_java_forward_and_transport(fixtures, prism_params, name, padded):
    with np.load(fixtures / name, allow_pickle=False) as host:
        result = check_fixture(host, prism_params, COMPILED, padded=padded)
        assert result['passed'], result


def test_external_vmap_and_truncation(fixtures, prism_params):
    with np.load(fixtures / 'empty.npz', allow_pickle=False) as host:
        batch = from_host(host, variant=V)
        row = jax.tree.map(lambda v: v[0], batch)
        assert row['EVENT_CATEGORY'].shape == (0, 12)
        one = jax.jit(lambda p, b: forward_one(p, b, variant=V))(prism_params, row)
        np.testing.assert_allclose(one.scores, host['SCORES'][0], atol=1e-4, rtol=0)
        assert one.chosen == host['CHOSEN'][0]
        with pytest.raises(ValueError, match='capacity truncates'):
            from_host(host, variant=V, actions=1)
        with pytest.raises(ValueError, match='width'):
            from_host(host)  # No schema fallback.


def test_seventh_gate_turn_composition():
    # NUKI must use the discard/riichi peak even if its own transition B is large.
    params = {
        'discardValue': dict(norm=np.ones(256), hidden=np.zeros((512, 256)), hiddenBias=np.zeros(512),
                             output=np.zeros(512), exact=np.array([1, 0, 0, 0, 0, 0, 0, 0])),
        'gates': dict(norm=np.ones(256), hidden=np.zeros((512, 768)), hiddenBias=np.zeros(512),
                      kindOffset=np.zeros((7, 512)), exactProjection=np.zeros((7, 512, 9)),
                      output=np.zeros((7, 512)), outputBias=np.array([2, 0, 0, 0, 0, 0, 5]),
                      exactOutput=np.zeros((7, 9))),
    }
    batch = dict(DISCARD_EXACT=np.array([[3, 0, 0, 0, 0, 0, 0, 0], [0] * 8, [99] + [0] * 7], np.float32),
                 ACTION_COLUMN=np.array([[0, 0, 1, 0, -1, 0], [0, 1, 1, 1, 0, 1], [0, 2, 1, 7, -1, 2]]),
                 ACTION_EXACT=np.zeros((3, 9)), ACTION_MASK=np.ones(3, bool), TRANSITION_MASK=np.ones(3, bool))
    scores = value_head(jax.tree.map(jax.numpy.asarray, params), jax.tree.map(jax.numpy.asarray, batch),
                        jax.numpy.zeros((3, 256)), jax.numpy.zeros((31, 256)), variant=V)
    np.testing.assert_array_equal(scores, [3, 5, 10])


def test_v3_greedy_nan_order_preserves_v760():
    s, p, mask = np.array([np.nan, 3, 4]), np.ones(3), np.ones(3, bool)
    assert greedy(s, p, mask, variant=V) == 2
    assert greedy(s, p, mask, variant=V760) == 0
