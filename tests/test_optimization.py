# SPDX-License-Identifier: GPL-3.0-only
"""Small hand-written feature and packed-job checks; no neural policy compilation."""
from fractions import Fraction
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from epsilonjax.batching import guarded
from epsilonjax import features, scoring, shape, state
from epsilonjax.actions import layout
from epsilonjax.policy import transition_bucket, transition_count, TRANSITION_BUCKETS


def test_guarded_jobs_keep_shared_tables_and_restore_spilled_rows():
    values = jnp.arange(20, dtype=jnp.int32).reshape(4, 5)
    enabled = (values % 3 != 0) | (values == 0)
    table = jnp.arange(1024, dtype=jnp.int32) + 7
    function = lambda x, active, table: guarded(active, lambda x, shared: shared[x] ** 2,
                                               jnp.int32(0), x, table)
    batched = jax.jit(jax.vmap(jax.vmap(function, in_axes=(0, 0, None)), in_axes=(0, 0, None)))
    np.testing.assert_array_equal(batched(values, enabled, table), np.where(enabled, (np.asarray(values) + 7) ** 2, 0))
    ir = batched.lower(values, enabled, table).compiler_ir().operation.get_asm(large_elements_limit=1)
    assert '4x1024x' not in ir and '5x1024x' not in ir


def test_hit_chances_match_exact_without_replacement_fractions():
    counts = [(n, k) for n in range(137) for k in range(n + 1)]
    n, k = np.asarray(counts, np.int32).T
    actual = jax.jit(shape.hit_chances)(jnp.asarray(k), jnp.asarray(n))
    expected = []
    for total, live in counts:
        miss, result = Fraction(1), []
        for draw in range(3):
            if draw < total:
                miss *= Fraction(max(total - live - draw, 0), total - draw)
            result.append(float(1 - miss) if total else 0.)
        expected.append(result)
    np.testing.assert_array_equal(actual, np.asarray(expected, np.float32))


def test_table_shape_and_ukeire_on_written_tenpai_hand():
    counts = np.bincount([0,1,2,9,10,11,18,19,20,27,27,27,28], minlength=34).astype(np.int32)
    distance, improving, waits, live, _ = jax.jit(shape.analyze)(counts, jnp.int32(0), jnp.zeros(34,jnp.int32), 4-counts)
    np.testing.assert_array_equal(distance, [0,0,5,7])
    np.testing.assert_array_equal(np.flatnonzero(waits), [28])
    np.testing.assert_array_equal(improving, waits)
    assert int(live) == 3


def test_vector_settlement_and_ladder_match_written_scalar_payments():
    s = state.empty_state()
    s['scores'] = np.array([30000,30000,23000,17000],np.int32)
    s['round'][state.DEALER] = 1
    s['round'][state.HONBA] = 2
    s['round'][state.KYOTAKU] = 1
    bases = [240,320,480,640,960,1280,1920,2000,3000,4000,6000,8000]
    expected = np.zeros((4,5),np.int32)
    for seat in range(1,4):
        for case in range(5):
            winner, loser = (0,seat) if case<3 else (seat,0)
            before = s['scores'][winner] > s['scores'][loser] or (s['scores'][winner] == s['scores'][loser] and winner<loser)
            grade = 1 if before else 14
            for index, base in enumerate(bases):
                if before:
                    break
                if case in (2,4):
                    delta = np.array([0 if p==winner else -(int(np.ceil(base*(2 if winner==1 or p==1 else 1)/100))*100+200) for p in range(4)])
                    delta[winner] = -delta.sum()+1000
                else:
                    gain = int(np.ceil(base*(6 if winner==1 else 4)/100))*100+600
                    delta = np.zeros(4,np.int32); delta[winner]=gain+1000;delta[loser]=-gain
                    if case==1:delta[loser]=0
                a,b=s['scores'][winner]+delta[winner],s['scores'][loser]+delta[loser]
                if a>b or (a==b and winner<loser):
                    grade=index+2;break
            expected[seat,case]=grade
    np.testing.assert_array_equal(jax.jit(features.ladder)(s),expected)


def test_suit_scoring_on_written_standard_seven_pairs_and_yakuman():
    cases = [
        ([0,0,0,1,2,3,10,11,12,19,20,21,31,31],31,[[800,2,50,0],[1280,3,40,0]]),
        ([0,0,9,9,18,18,27,27,28,28,31,31,33,33],33,[[1600,4,25,0],[2000,5,25,0]]),
        ([31,31,31,32,32,32,33,33,33,0,1,2,27,27],27,[[8000,0,0,1]]*2),
        ([0,8,9,17,18,26,27,28,29,30,31,32,33,27],27,[[8000,0,0,1]]*2),
    ]
    score = jax.jit(scoring.score_completed)
    for tiles, tile, expected in cases:
        counts = np.bincount(tiles,minlength=34).astype(np.int32)
        actual = score(counts,jnp.full((4,5),-1,jnp.int32),jnp.int32(tile),jnp.zeros(34,jnp.int32),
                       jnp.zeros(3,bool),jnp.int32(27),jnp.int32(27),jnp.int32(1))
        np.testing.assert_array_equal(actual[0,:,0],expected)


def test_transition_buckets_cover_boundaries_and_mask_the_batch_maximum():
    counts=jnp.array([1,32,33,64,65,128,129,192,193,352],jnp.int32)
    np.testing.assert_array_equal(jax.jit(jax.vmap(transition_bucket))(counts),[0,0,1,1,2,2,3,3,4,4])
    s=state.empty_state()
    s['hand']=np.bincount([0,1,2,9,10,11,18,19,20,27,27,27,28,33],minlength=34).astype(np.int32)
    s['legal_count']=np.int32(3)
    s['legal'][:3]=[[0,28,1,-1,28],[6,28,1,-1,115],[0,28,3,-1,71]]
    assert int(jax.jit(transition_count)(s))==2  # discard twins share one transition


def test_adaptive_batch_switch_executes_smallest_fitting_bucket(monkeypatch):
    from epsilonjax import policy
    traces=[]
    monkeypatch.setattr(policy,'transition_count',lambda state,*,variant:state['count'])
    def fixed(params,state,*,transitions,bf16,variant):
        traces.append(transitions)
        return policy.Decision(jnp.full(2,transitions,jnp.float32),jnp.int32(0),state['tag'],state['count'],jnp.int32(transitions))
    monkeypatch.setattr(policy,'decide',fixed)
    execute=jax.jit(policy.decide_batch)
    states=dict(count=jnp.array([4,13,43,352],jnp.int32),tag=jnp.arange(4,dtype=jnp.int32),legal=jnp.full((4,32,5),-1,jnp.int32))
    active=jnp.array([True,True,True,False])
    result=execute(jnp.float32(0),states,active=active)
    np.testing.assert_array_equal(result.transition_capacity,[64]*4)
    np.testing.assert_array_equal(result.engine_action,np.arange(4))
    with jax.transfer_guard_device_to_host('disallow'):
        second=execute(jnp.float32(0),states,active=jnp.ones(4,bool))
        jax.block_until_ready(second)
    np.testing.assert_array_equal(second.transition_capacity,[352]*4)
    assert traces==list(TRANSITION_BUCKETS)
