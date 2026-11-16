# Tests PrismNetwork.java / saveParameters from Epsilon commit 6a3698f.
# Added 2026-11-16 by EpsilonJAX contributors. GPL-3.0-only.
import os
from pathlib import Path

import pytest

from epsilonjax.weights import load


@pytest.fixture(scope='session')
def weights_path():
    return Path(os.environ.get('EPSILONJAX_WEIGHTS',
                '/var/tmp/epsilon-port/model/epsilon-prism-v760/m0/weights.bin'))


@pytest.fixture(scope='session')
def params(weights_path):
    return load(weights_path)
