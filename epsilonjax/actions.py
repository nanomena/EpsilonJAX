# Ports AfterHand, PostCallDiscards, Twins and Prior, Epsilon 6a3698f.
# Modified 2026-11-16 by EpsilonJAX contributors. GPL-3.0-only.
"""Legal-order transitions, physical tile selection and the p0 tie prior."""

import jax
import jax.numpy as jnp
import numpy as np

from . import state as st
from .variants import V760, PRISM_3P, require_variant
from .precision import enable_x64


def apply(s, action, *, variant=V760):
    """Apply action to the observer hand, retaining the physical meld metadata."""
    variant = require_variant(variant)
    kind, tile, selection, base, _ = action
    c = s["hand"]
    red = s["hand_red"]
    m = s["melds"][0]
    uses = (selection == 2) | (selection == 4)
    call = (kind >= 1) & (kind <= 3)
    chi = kind == 1
    pon = kind == 2
    kan = (kind >= 3) & (kind <= 5)
    discard = (kind == 0) | (kind == 6)
    consume = jnp.where(
        chi,
        (
            (jnp.arange(34) >= base)
            & (jnp.arange(34) <= base + 2)
            & (jnp.arange(34) != s["round"][st.LAST_TILE])
        ).astype(jnp.int32),
        (jnp.arange(34) == tile)
        * jnp.where(
            pon,
            2,
            jnp.where(
                kind == 3,
                3,
                jnp.where(kind == 4, 4, jnp.where((kind == 5) | discard, 1, 0)),
            ),
        ),
    )
    fives = jnp.array([4, 13, 22])
    consumed_red = (
        red & (consume[fives] > 0) & (uses | (consume[fives] > (c[fives] - red)) | kan)
    )
    if variant is PRISM_3P:
        consume = jnp.where(kind == 11, (jnp.arange(34) == 30).astype(jnp.int32), consume)
    c = c - consume
    red = red & ~consumed_red
    called_red = call & (s["round"][st.LAST_RED] != 0)
    aka = jnp.where(called_red, 1, jnp.where(jnp.any(consumed_red), 2, 0))
    mkind = kind - 1
    mb = jnp.where(chi, base, tile)
    called = jnp.where(kind == 4, -1, s["round"][st.LAST_TILE])
    source = jnp.where(kind == 4, -1, s["round"][st.LAST_SEAT])
    slot = jnp.minimum(jnp.sum(m[:, 0] >= 0), 3)
    slot = jnp.where(kind == 5, jnp.argmax((m[:, 0] == 1) & (m[:, 1] == tile)), slot)
    old = m[slot]
    created = jnp.array([mkind, mb, called, source, aka])
    upgraded = old.at[0].set(4).at[4].set(jnp.where(jnp.any(consumed_red), 3, old[4]))
    created = jnp.where(kind == 5, upgraded, created)
    m = m.at[slot].set(jnp.where(call | kan, created, old))
    return c, red, m


def call_discards(s, action, *, variant=V760):
    """Eleven slots, physical tile ascending and red before non-red."""
    c, red, _ = apply(s, action, variant=variant)
    kind, _, _, base, _ = action
    called = s["round"][st.LAST_TILE]
    suji = jnp.where(
        called == base, base + 3, jnp.where(called == base + 2, base - 1, -1)
    )
    forbidden = (jnp.arange(34) == called) | (
        (kind == 1) & (suji >= 0) & (suji // 9 == base // 9) & (jnp.arange(34) == suji)
    )
    has_red = jnp.zeros(34, bool).at[jnp.array([4, 13, 22])].set(red)
    # Two possible physical copies per type: red, non-red. No tsumogiri after call.
    allowed = jnp.stack([has_red, c > has_red], -1) & ~forbidden[:, None]
    indices = jnp.nonzero(allowed.reshape(-1), size=11, fill_value=0)[0]
    result = jnp.stack([indices // 2, jnp.where(indices % 2 == 0, 2, 1)], -1)
    return result, jnp.sum(allowed)


def layout(s, transitions, *, variant=V760):
    variant = require_variant(variant)
    legal = s["legal"]
    n = len(legal)
    idx = jnp.arange(n)
    valid = idx < s["legal_count"]
    kind, tile, sel = legal[:, 0], legal[:, 1], legal[:, 2]
    red = (sel == 2) | (sel == 4)
    discard = (kind == 0) | (kind == 6)
    same = (idx[:, None] == idx[None, :]) | (
        discard[:, None]
        & (kind[:, None] == kind[None, :])
        & (tile[:, None] == tile[None, :])
        & (red[:, None] == red[None, :])
    )
    representative = jnp.min(jnp.where(same & valid[None, :], idx[None, :], n), -1)
    representative = jnp.minimum(representative, n - 1)
    calls, call_count = jax.vmap(lambda a: call_discards(s, a, variant=variant))(legal)
    counts = (
        jnp.where((kind == 1) | (kind == 2), call_count, 1)
        * valid
        * (representative == idx)
    )
    first = jnp.cumsum(counts) - counts
    t = jnp.arange(transitions)
    action = jnp.sum(t[:, None] >= jnp.cumsum(counts)[None, :], -1)
    action = jnp.minimum(action, n - 1)
    sub = t - first[action]
    discard_call = calls[action, jnp.clip(sub, 0, 10)]
    response = (s["round"][st.KIND] == 1) | (s["round"][st.KIND] == 2)
    if variant is PRISM_3P:
        response |= s["round"][st.KIND] == 4
    roles = jnp.asarray([0, 2, 2, 2, 3, 3, 1, 4, 5, 8, 6, 7] if variant is PRISM_3P else st.ACTION_ROLES)
    pass_action = jnp.argmax((kind == 9) & valid)
    base = jnp.where(response & (kind != 9), pass_action, -1)
    # RIICHI's BASE keeps tsumogiri and red selection, unlike twin identity.
    dama = (
        (kind[None, :] == 0)
        & (tile[:, None] == tile[None, :])
        & (sel[:, None] == sel[None, :])
        & valid[None, :]
    )
    base = jnp.where(kind == 6, jnp.argmax(dama, -1), base)
    columns = jnp.stack(
        [
            jnp.zeros(n, jnp.int32),
            first[representative],
            counts,
            roles[jnp.maximum(kind, 0)],
            base,
            representative,
        ],
        -1,
    )
    columns = jnp.where(valid[:, None], columns, 0)
    return dict(
        columns=columns,
        action=action,
        call_discard=discard_call,
        mask=t < jnp.sum(counts),
        count=jnp.sum(counts),
        action_mask=valid,
    )


def prior(s, columns, shanten, ukeire, *, variant=V760):
    kind = s["legal"][:, 0]
    valid = jnp.arange(len(kind)) < s["legal_count"]
    discard = ((kind == 0) | (kind == 6)) & valid
    call = ((kind == 1) | (kind == 2)) & valid
    rep = columns[:, 5]
    first = columns[rep, 1]
    # Match the deliberate Java fp32 normalize/de-normalize, without compiler FMA.
    shanten_lookup = np.float32(9) * (
        (np.arange(10, dtype=np.float32) + 1) / np.float32(9)
    ) - np.float32(1)
    ukeire_lookup = np.float32(136) * (
        np.arange(137, dtype=np.float32) / np.float32(136)
    )
    # Prior.java deliberately promotes these float features to double. Keep
    # this local so the transformer and its parameters remain fp32.
    with enable_x64():
        sh = jnp.asarray(shanten_lookup)[jnp.maximum(shanten[first], 0)].astype(
            jnp.float64
        )
        uk = jnp.asarray(ukeire_lookup)[ukeire[first]].astype(jnp.float64)
        q = -4 * sh + jnp.float64(0.05) * uk
        maximum = jnp.max(jnp.where(discard, q, -1e30))
        normalizer = (
            maximum
            + jnp.log(jnp.sum(jnp.where(discard, jnp.exp(q - maximum), 0)) + 1e-300)
            - jnp.log(jnp.maximum(discard.sum(), 1).astype(jnp.float64))
        )
        z = jnp.where(discard & (discard.sum() >= 2), q - normalizer, 0)
        single_group = (discard.sum() == s["legal_count"]) | (
            call.sum() == s["legal_count"]
        )
        discard_shift = jnp.log(jnp.maximum(discard.sum(), 1).astype(jnp.float64))
        call_shift = jnp.log(jnp.maximum(call.sum(), 1).astype(jnp.float64))
        z -= jnp.where(
            single_group,
            0,
            jnp.where(discard, discard_shift, jnp.where(call, call_shift, 0)),
        )
        weights = jnp.where(valid, jnp.exp(z - jnp.max(jnp.where(valid, z, -1e30))), 0)
        p = (weights / jnp.sum(weights)).astype(jnp.float32)
        return jnp.where(valid, jnp.maximum(p, jnp.finfo(jnp.float32).tiny), 0)


def engine_action(s, chosen):
    """Map the selected legal index back to the engine's opaque action ID."""
    return s["legal"][chosen, 4]


def played_index(s, chosen, *, variant=V760):
    """Released 3P TwinDiscard.TSUMOGIRI conversion, after raw greedy selection."""
    if require_variant(variant) is not PRISM_3P:
        return chosen
    # A closed-over host state still needs device indexing when chosen is traced.
    legal = jnp.asarray(s['legal'])
    action = legal[chosen]
    red = (legal[:, 2] == 2) | (legal[:, 2] == 4)
    chosen_red = (action[2] == 2) | (action[2] == 4)
    twins = ((legal[:, 0] == action[0]) & (legal[:, 1] == action[1]) &
             (red == chosen_red) & ((legal[:, 2] == 3) | (legal[:, 2] == 4)) &
             (jnp.arange(len(legal)) < s['legal_count']))
    discard = (action[0] == 0) | (action[0] == 6)
    return jnp.where(discard & jnp.any(twins), jnp.argmax(twins), chosen)
