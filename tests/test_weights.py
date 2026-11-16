# Tests PrismNetwork.java and DJL saveParameters from Epsilon commit 6a3698f.
# Added 2026-11-16 by EpsilonJAX contributors. GPL-3.0-only.
import struct

import numpy as np
import pytest

from epsilonjax.weights import INFERENCE_PARAMETERS, SHAPES, TOTAL_PARAMETERS, load


def test_all_shapes_and_parameter_totals(params):
    assert len(SHAPES) == 84
    assert sum(np.prod(shape) for shape in SHAPES.values()) == TOTAL_PARAMETERS == 1_939_604
    assert sum(value.size for block in params.values() for value in block.values()) == INFERENCE_PARAMETERS == 1_766_610
    assert set(params) == {'stateEmbedding', 'encoder0', 'encoder1', 'finalNorm', 'candidate', 'discardValue', 'gates'}
    for block, values in params.items():
        for name, value in values.items():
            assert value.shape == SHAPES[block + '.' + name]
            assert value.dtype == np.float32


def test_corrupt_and_truncated_streams(weights_path, tmp_path):
    original = weights_path.read_bytes()
    truncated = tmp_path / 'truncated.bin'
    truncated.write_bytes(original[:-1])
    with pytest.raises(ValueError, match='truncated'):
        load(truncated)
    corrupt = bytearray(original)
    # The first [149,16] table dimension. Change only a shape declaration.
    offset = original.index(struct.pack('>iqq', 2, 149, 16))
    struct.pack_into('>q', corrupt, offset + 4, 148)
    broken = tmp_path / 'shape.bin'
    broken.write_bytes(corrupt)
    with pytest.raises(ValueError, match='wrong shape'):
        load(broken)
    # Validate skipped training heads too.
    offset = original.index(struct.pack('>iqq', 2, 58, 128))
    corrupt = bytearray(original)
    struct.pack_into('>q', corrupt, offset + 4, 57)
    broken.write_bytes(corrupt)
    with pytest.raises(ValueError, match='wrong shape for outcome.output'):
        load(broken)
