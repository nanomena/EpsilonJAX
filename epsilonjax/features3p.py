# SPDX-License-Identifier: GPL-3.0-only
# Ports ScoreLadder/WaitProjection/WinFacts/Settlement/Progression, c3b4683.
# Adapted 2026-11-20 by EpsilonJAX contributors.
"""Rule-exact public features and visible win settlement, all pure JAX."""

import jax
import jax.numpy as jnp
from functools import partial

from . import state as st
from .scoring import meld_counts, score_completed
from .shape import ORPHANS
from .variants import PRISM_3P


def ranks(scores, observer):
    absolute = (observer + jnp.arange(3)) % 3
    return jnp.sum(
        (scores[..., None, :] > scores[..., :, None])
        | (
            (scores[..., None, :] == scores[..., :, None])
            & (absolute[None, :] < absolute[:, None])
        ),
        axis=-1,
    )


def finished(scores, round_info, dealer_outcome=None):
    """Progression.finishes; outcome 0=passes, 1=continues, 2=abortive."""
    r = round_info
    rank = ranks(scores, r[st.OBSERVER])
    continues = r[st.DEALER] == 0 if dealer_outcome is None else dealer_outcome == 1
    abortive = False if dealer_outcome is None else dealer_outcome == 2
    top_reached = jnp.max(scores, -1) >= 40000
    dealer = r[st.DEALER]
    late = jnp.where(continues,
        (scores[..., dealer] >= 40000) & (rank[..., dealer] == 0),
        top_reached | (r[st.KYOKU] == 8))
    return jnp.any(scores < 0, -1) | ((r[st.KYOKU] >= 5) & ~jnp.asarray(abortive) & late)


def settle(base, winner, from_seat, dealer, honba, kyotaku=0):
    """Broadcast base/from/etc; output last axis is three relative seat deltas."""
    base, winner, from_seat, dealer, honba, kyotaku = jnp.broadcast_arrays(base, winner, from_seat, dealer, honba, kyotaku)
    dealer_win = winner == dealer
    ceil100 = lambda x: (x + 99) // 100 * 100
    paid_ron = ceil100(base * jnp.where(dealer_win, 6, 4)) + honba * 200
    seats = jnp.arange(3)
    payment = (
        ceil100(
            base[..., None] * jnp.where(dealer_win[..., None], 2, jnp.where(seats == dealer[..., None], 2, 1))
        )
        + honba[..., None] * 100
    )
    payment = jnp.where(seats == winner[..., None], 0, payment)
    tsumo = jnp.where(
        seats == winner[..., None], payment.sum(-1, keepdims=True) + kyotaku[..., None] * 1000, -payment
    )
    ron = jnp.where(
        seats == winner[..., None],
        paid_ron[..., None] + kyotaku[..., None] * 1000,
        jnp.where(seats == from_seat[..., None], -paid_ron[..., None], 0),
    )
    return jnp.where((from_seat == winner)[..., None], tsumo, ron)


def next_round(scores, round_info, dealer_outcome, *, win, remaining_deposits=0):
    """Progression.next after settlement; scores already include win deposits.

    Returns scores, round, honba, deposits, game_over. Remaining draw deposits
    go to the initial-seat-tie-broken top only when the game finishes.
    """
    ends = finished(scores, round_info, dealer_outcome)
    top = jnp.argmin(ranks(scores, round_info[st.OBSERVER]))
    paid = scores + (jnp.arange(3) == top) * jnp.where(ends, remaining_deposits*1000, 0)
    passes = dealer_outcome == 0
    kyoku = round_info[st.KYOKU] + (~ends & passes)
    honba = jnp.where(ends, round_info[st.HONBA],
                      jnp.where(passes & win, 0, round_info[st.HONBA]+1))
    return paid, kyoku, honba, jnp.where(ends, 0, remaining_deposits), ends


@jax.jit
@partial(jax.named_call, name='epsilon_exact')
def ladder(s):
    r = s["round"]
    scores = s["scores"]
    absolute = (r[st.OBSERVER] + jnp.arange(3)) % 3
    bases = jnp.array(
        [240, 320, 480, 640, 960, 1280, 1920, 2000, 3000, 4000, 6000, 8000]
    )
    seat, case = jnp.arange(1, 3)[:, None], jnp.arange(5)[None, :]
    winner, loser = jnp.where(case < 3, 0, seat), jnp.where(case < 3, seat, 0)
    dealer_win = (winner == r[st.DEALER])[..., None]
    ceil100 = lambda value:(value + 99)//100*100
    ron = ceil100(bases * jnp.where(dealer_win,6,4)) + r[st.HONBA]*200
    tsumo_gain = jnp.where(dealer_win,2*ceil100(2*bases),ceil100(2*bases)+ceil100(bases)) + r[st.HONBA]*200
    tsumo_loss = ceil100(bases*jnp.where(dealer_win | (loser == r[st.DEALER])[...,None],2,1)) + r[st.HONBA]*100
    tsumo = ((case == 2) | (case == 4))[...,None]
    winning = jnp.where(tsumo,tsumo_gain,ron) + r[st.KYOTAKU]*1000
    losing = jnp.where((case == 1)[...,None],0,jnp.where(tsumo,tsumo_loss,ron))
    def above(a, b):
        return (a > b) | ((a == b) & (absolute[winner] < absolute[loser])[..., None])
    passed = above(scores[winner][..., None] + winning, scores[loser][..., None] - losing)
    grade = jnp.min(jnp.where(passed, jnp.arange(12) + 2, 14), axis=-1)
    grade = jnp.where(above(scores[winner][..., None], scores[loser][..., None])[..., 0], 1, grade)
    return jnp.zeros((3, 5), jnp.int32).at[1:].set(grade)


def seat_facts(s, h):
    m = s["melds"]
    kind = m[:, :, 0]
    base = m[:, :, 1]
    active = kind >= 0
    fixed = meld_counts(m)
    count = active.sum(-1)
    closed = jnp.all((kind < 0) | (kind == 3), -1)
    seatwind = 27 + (jnp.arange(3) - s["round"][st.DEALER]) % 3
    roundwind = 27 + s["round"][st.KYOKU] // 3
    yakuhai = jnp.where(
        base >= 31,
        1,
        (base == seatwind[:, None]).astype(jnp.int32) + (base == roundwind),
    )
    yakuhai = jnp.sum(yakuhai * (kind > 0), -1)
    suits = jnp.any(active[:, :, None] & (base[:, :, None] // 9 == jnp.arange(3)), 1)
    open_suit = jnp.where(
        count == 0,
        0,
        jnp.where(
            suits.sum(-1) > 1,
            0,
            jnp.where(suits.sum(-1) == 0, 4, jnp.sum(suits * jnp.array([3, 1, 2])[h["canonical"]], -1)),
        ),
    )
    tanyao = (count > 0) & ~jnp.any(fixed * jnp.asarray(ORPHANS), axis=(-1, -2))
    dora = jnp.sum(fixed * h["dora"], axis=(-1, -2)) + jnp.sum(
        (m[:, :, 4] > 0) & active, -1
    )
    ev = h["events"]
    bad = h["discard"] & (
        (ev[:, 6] >= 0) | ~jnp.asarray(ORPHANS)[jnp.maximum(ev[:, 2], 0)]
    )
    nagashi = ~jnp.any(bad[:, None] & (ev[:, 1, None] == jnp.arange(3)), 0)
    columns = [
        jnp.arange(3) + 1,
        (jnp.arange(3) - s["round"][st.DEALER]) % 3 + 1,
        ranks(s["scores"], s["round"][st.OBSERVER]) + 1,
        s["riichi"] + 1,
        s["ippatsu"],
        closed,
        h["discards"] == 0,
        count,
        (kind >= 2).sum(-1),
        h["nuki"],
        h["discards"],
        yakuhai,
        open_suit,
        tanyao,
        dora,
        nagashi,
    ]
    return jnp.concatenate([jnp.stack(columns, -1).astype(jnp.int32), ladder(s)], -1)


@jax.jit
@partial(jax.named_call, name='epsilon_exact')
def project_waits(s, h, scores, waits, declares, ron_blocked, stance):
    """scores[34,2,2,2,4], conditional-on-win DISCARD_EXACT[8]."""
    base = scores[:, stance, :, :, 0]
    # [wait,method,red,source]. Ron averages both possible payers.
    from_seat = jnp.array([[1, 2], [0, 0]])
    delta = settle(
        base[:, :, :, None],
        0,
        from_seat[None, :, None, :],
        s["round"][st.DEALER],
        s["round"][st.HONBA],
    )
    before_sticks = s["scores"] + delta - jnp.array([1000, 0, 0]) * declares
    after = before_sticks + jnp.array([1000, 0, 0]) * (
        s["round"][st.KYOTAKU] + declares
    )
    ends = finished(after, s["round"])
    rank = ranks(after, s["round"][st.OBSERVER])[..., 0]
    copies = jnp.stack(
        [h["unseen"] - h["unseen_red"], h["unseen_red"].astype(jnp.int32)], -1
    )
    weight = (
        copies[:, None, :, None]
        * (base > 0)[:, :, :, None]
        * waits[:, None, None, None]
    )
    weight = weight * jnp.array([[1, 1], [1, 0]])[None, :, None, :]
    total_weight = jnp.sum(weight, axis=(0, 2, 3))
    denom = jnp.where(total_weight == 0, 1, total_weight)
    ends_value = jnp.sum(weight * ends, axis=(0, 2, 3)) / denom
    # Rational Tenhou utilities, integer accumulation before conversion.
    utility = jnp.array([1, 0, -1])[rank] * ends
    utility_value = (
        jnp.sum(weight * utility, axis=(0, 2, 3)).astype(jnp.float32) / denom
    )
    points = (
        jnp.sum(weight * (after[..., 0] - s["scores"][0]), axis=(0, 2, 3)).astype(
            jnp.float32
        )
        / denom
    )
    values = jnp.stack([ends_value, utility_value, points], -1)
    values = jnp.where((total_weight != 0)[:, None], values, 0)
    values = values.at[0].set(jnp.where(ron_blocked, 0, values[0]))
    return jnp.concatenate(
        [jnp.array([1.0, jnp.sum(waits * h["unseen"])]), values.reshape(-1)]
    )


@jax.jit
@partial(jax.named_call, name='epsilon_exact')
def win_facts(s, h, kind, tables=None):
    r = s["round"]
    tsumo = kind == 7
    tile = r[st.LAST_TILE]
    counts = s["hand"] + ((jnp.arange(34) == tile) & ~tsumo)
    fixed = meld_counts(s["melds"][0])
    m = s["melds"][0]
    red = s["hand_red"] | jnp.any(
        (m[:, 4] > 0)[:, None]
        & (m[:, 1, None] // 9 == jnp.arange(3))
        & (m[:, 0] >= 0)[:, None],
        0,
    )
    red |= (jnp.array([4, 13, 22]) == tile) & (r[st.LAST_RED] != 0) & ~tsumo
    source = jnp.where(
        (r[st.LAST] == 3) & (r[st.KAN_KIND] == 1),
        2,
        jnp.where(r[st.RINSHAN] != 0, 1, jnp.where(r[st.WALL] == 0, 3, 0)),
    )
    score = score_completed(
        counts,
        m,
        tile,
        h["dora"],
        red,
        27 + (-r[st.DEALER]) % 3,
        27 + r[st.KYOKU] // 3,
        s["riichi"][0],
        ippatsu=s["ippatsu"][0],
        source=source,
        first_draw=(h["discards"][0] == 0) & ~h["call_made"] & ~jnp.any(h["nuki"]),
        tables=tables, nuki=h["nuki"][0], variant=PRISM_3P,
    )[1, tsumo.astype(jnp.int32), 0]
    base, han, fu, yakuman = score
    full = counts + fixed.sum(0)

    # Pao chooses the last of three dragon melds, otherwise four wind melds.
    def liable(relevant, required):
        relevant = relevant & (m[:, 0] >= 0)
        index = jnp.argmax(jnp.cumsum(relevant) == required)
        return jnp.where(
            (relevant.sum() >= required) & (m[index, 0] != 3), m[index, 3], -1
        )

    dragon = liable(m[:, 1] >= 31, 3)
    wind = liable((m[:, 1] >= 27) & (m[:, 1] < 31), 4)
    pao = jnp.where(
        jnp.all(full[31:] >= 3) & (dragon >= 0),
        dragon,
        jnp.where(jnp.all(full[27:31] >= 3), wind, -1),
    )
    pao = jnp.where(yakuman > 0, pao, -1)
    from_seat = jnp.where(tsumo, 0, r[st.LAST_SEAT])
    pao = jnp.where(~tsumo & (pao == from_seat), -1, pao)
    payment = settle(base, 0, from_seat, r[st.DEALER], r[st.HONBA])
    gain = payment[0]
    ron_base = (base * jnp.where(r[st.DEALER] == 0, 6, 4) + 99) // 100 * 100
    pao_delta = jnp.where(jnp.arange(3) == pao, -gain, 0).at[0].set(gain)
    shared = (
        jnp.where(
            jnp.arange(3) == pao,
            -ron_base // 2 - r[st.HONBA] * 200,
            jnp.where(jnp.arange(3) == from_seat, -ron_base // 2, 0),
        )
        .at[0]
        .set(gain)
    )
    payment = jnp.where(
        pao >= 0, jnp.where(tsumo | (pao == from_seat), pao_delta, shared), payment
    )
    after = s["scores"] + payment
    after = after.at[0].add(r[st.KYOTAKU] * 1000)
    ends = finished(after, r)
    rank = ranks(after, r[st.OBSERVER])[0]
    exact = jnp.concatenate(
        [
            jnp.array(
                [ends, jnp.where(ends, jnp.array([1.0, 0.0, -1.0])[rank], 0)]
            ),
            (jnp.arange(3) == rank).astype(jnp.float32),
            jnp.array(
                [
                    (after[0] - s["scores"][0]) / 10000,
                    (r[st.DEALER] == 0) & ~ends,
                    pao >= 0,
                    s["riichi"][0] != 0,
                ]
            ),
        ]
    )
    fu_code = jnp.where(
        fu > 110, 11, jnp.where(fu == 20, 1, jnp.where(fu == 25, 2, fu // 10))
    )
    return exact, jnp.array(
        [
            jnp.minimum(han, 13),
            fu_code,
            yakuman,
            jnp.where(s["riichi"][0] != 0, 1 + jnp.sum(h["indicator"]), 0),
        ]
    )
