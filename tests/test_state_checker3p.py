# SPDX-License-Identifier: GPL-3.0-only
"""Near-tie acceptance boundaries, using NumPy-only fake forward outputs."""
from types import SimpleNamespace

import numpy as np
import pytest

from tools.check_parity_3p import NEAR_TIE_THRESHOLD
from tools.check_state_parity_3p import model_check


def check(fp32, *, bf16=True, chosen=1, played=None, nonfinite=False, error=0., padding=0.):
    reference = np.zeros(len(fp32), np.float32)
    scores = np.r_[reference+error, padding].astype(np.float32)
    if nonfinite:
        scores[chosen] = np.nan
    output = SimpleNamespace(chosen=chosen, scores=scores)
    twins = np.arange(len(fp32), dtype=np.int32)
    host = dict(ROW_COLUMN=np.array([[0, 0, 0, len(fp32), 0, 0, 0]]),
        SCORES=np.asarray([fp32], np.float32), BF16_SCORES=reference[None],
        CHOSEN=np.array([0]), BF16_CHOSEN=np.array([0]),
        PLAYED=np.array([0]), BF16_PLAYED=np.array([0]), TWIN_PLAY_MAP=twins[None],
        STATE_legal=np.array([[(0, 9+i, 1, -1, i) for i in range(len(fp32))]], np.int32))
    # FP32 numeric comparison must use its own reference scores.
    if not bf16:
        output.scores[:len(fp32)] = np.asarray(fp32, np.float32)+error
    state = None if played is None else dict(legal_count=len(fp32))
    return model_check(lambda *args: output, lambda *args: played, None, {}, state, host, 0, bf16)


def test_bf16_pair_gap_accepts_rounding_and_reports_both_actions():
    result = check([1e-5, 0.])
    assert result['passed'] and result['near_tie'] and result['accepted_rounding']
    assert result['chosen'] == 1 and result['java_chosen'] == 0
    assert result['action'] != result['java_action']
    assert result['gap_precision'] == 'java_fp32'
    assert result['gap'] == pytest.approx(1e-5)


@pytest.mark.parametrize('gap', [NEAR_TIE_THRESHOLD, .01])
def test_bf16_at_or_above_threshold_fails(gap):
    assert not check([gap, 0.])['passed']


def test_small_top_two_margin_does_not_excuse_a_distant_third_action():
    assert not check([.01, .01-1e-6, 0.], chosen=2)['passed']


def test_fp32_disagreement_always_fails_even_at_exact_tie():
    assert not check([0., 0.], bf16=False)['passed']


@pytest.mark.parametrize('extra', [dict(nonfinite=True), dict(error=.03), dict(padding=1.), dict(played=0)])
def test_near_ties_preserve_numeric_padding_and_twin_checks(extra):
    assert not check([1e-5, 0.], **extra)['passed']
