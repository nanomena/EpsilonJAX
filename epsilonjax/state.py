# Ports Observation, EventTable, TileCounts and SuitCanonicalizer, Epsilon 6a3698f.
# Modified 2026-11-16 by EpsilonJAX contributors. GPL-3.0-only.
# Packed exact-feature optimization: 2026-11-18, EpsilonJAX contributors.
"""Engine-neutral fixed-shape state and public-history derivation.

See notes/state-schema.md for the versioned wire contract. Seats are relative
to the observer; tile IDs are physical m/p/s/honor, never canonicalized by engines.
"""

import jax
import jax.numpy as jnp
import numpy as np
from functools import partial

from .scoring import meld_counts

# ROUND columns (all int32). Last event: none=0, draw=1, discard=2, kan=3.
(
    KIND,
    OBSERVER,
    DEALER,
    KYOKU,
    HONBA,
    KYOTAKU,
    WALL,
    TEMPORARY,
    LAST,
    LAST_SEAT,
    LAST_TILE,
    LAST_RED,
    RINSHAN,
    KAN_KIND,
    DEFERRED,
) = range(15)
# Event: kind/author/tile/red/tsumogiri/riichi/called_by/called_tile/source/aka_source.
# kind: discard=0, chi=1, pon=2, daiminkan=3, ankan=4, kakan=5, indicator=6.
# Meld: kind/base/called/source/aka_source; kind chi=0,...,kakan=4; absent=-1.
# Action: kind/main_tile/selection/chi_base/engine_id. Absent kind=-1.
ACTION_ROLES = np.array([0, 2, 2, 2, 3, 3, 1, 4, 5, 7, 6], np.int32)


def empty_state(*, events=128, actions=32, variant=None):
    """Allocate one host state; engines fill a contiguous legal-action prefix."""
    if variant is not None:
        from .variants import PRISM_3P, require_variant
        if require_variant(variant) is PRISM_3P:
            from .state3p import empty_state as allocate
            return allocate(events=events, actions=actions)
    return dict(
        round=np.zeros(15, np.int32),
        scores=np.full(4, 25000, np.int32),
        hand=np.zeros(34, np.int32),
        hand_red=np.zeros(3, bool),
        riichi=np.zeros(4, np.int32),
        ippatsu=np.zeros(4, bool),
        initial_indicator=np.array([0, 0], np.int32),
        events=np.full((events, 10), -1, np.int32),
        event_head=np.int32(0),
        event_count=np.int32(0),
        melds=np.full((4, 4, 5), -1, np.int32),
        legal=np.full((actions, 5), -1, np.int32),
        legal_count=np.int32(0),
    )


def validate(state, *, variant=None):
    """Host boundary validation; refuse truncated histories and malformed padding."""
    if variant is not None:
        from .variants import PRISM_3P, require_variant
        if require_variant(variant) is PRISM_3P:
            from .state3p import validate as check
            return check(state)
    s = {k: np.asarray(v) for k, v in state.items()}
    expected = empty_state(events=s["events"].shape[0], actions=s["legal"].shape[0])
    if set(s) != set(expected):
        raise ValueError("state keys differ from schema v1")
    for k, v in expected.items():
        if s[k].shape != v.shape:
            raise ValueError(f"{k}: expected {v.shape}, got {s[k].shape}")
    n, e = int(s["legal_count"]), int(s["event_count"])
    if not 1 <= n <= len(s["legal"]) or not 0 <= e <= len(s["events"]):
        raise ValueError("state capacity exceeded or no legal action")
    if np.any((s["hand"] < 0) | (s["hand"] > 4)):
        raise ValueError("invalid hand counts")
    if np.any((s["legal"][:n, 0] < 0) | (s["legal"][:n, 0] > 10)):
        raise ValueError("invalid legal action kind")
    if np.any(s["legal"][n:, 0] != -1):
        raise ValueError("legal padding must have kind=-1")
    if not 0 <= int(s["event_head"]) < len(s["events"]):
        raise ValueError("invalid ring head")
    return s


def dora_from(t):
    return jnp.where(
        t < 27,
        t // 9 * 9 + (t + 1) % 9,
        jnp.where(t < 31, 27 + (t - 26) % 4, 31 + (t - 30) % 3),
    )


@partial(jax.named_call, name='epsilon_history')
def history(s, *, variant=None):
    """Decode ring, counts, safety, links, suit permutation. Pure JAX."""
    if variant is not None:
        from .variants import PRISM_3P, require_variant
        if require_variant(variant) is PRISM_3P:
            from .state3p import history as sanma_history
            return sanma_history(s)
    ev = s["events"][
        (s["event_head"] + jnp.arange(len(s["events"]))) % len(s["events"])
    ]
    pos = jnp.arange(len(ev))
    valid = pos < s["event_count"]
    kind, author, tile, red, tsumogiri, riichi, called, called_tile, source, aka = ev.T
    discard = valid & (kind == 0)
    meld = valid & (kind >= 1) & (kind <= 5)
    indicator = valid & (kind == 6)
    one_tile = jnp.arange(34)[None, :] == tile[:, None]
    seats = jnp.arange(4)
    own = author[:, None] == seats[None, :]
    discards = jnp.sum(discard[:, None] & own, 0)
    last_discard = jnp.max(jnp.where(discard[:, None] & own, pos[:, None], -1), 0)
    declaration = jnp.min(
        jnp.where((discard & (riichi != 0))[:, None] & own, pos[:, None], 999), 0
    )
    declaration = jnp.where(declaration == 999, -1, declaration)
    discard_index = (
        jnp.sum(
            (pos[None, :] <= pos[:, None])
            & (author[None, :] == author[:, None])
            & discard[None, :],
            -1,
        )
        - 1
    )
    river = jnp.any((discard[:, None] & own)[:, :, None] & one_tile[:, None, :], 0)
    after_riichi = jnp.any(
        (
            discard[:, None]
            & ~own
            & (declaration[None, :] >= 0)
            & (pos[:, None] > declaration[None, :])
        )[:, :, None]
        & one_tile[:, None, :],
        0,
    )
    cycle = jnp.any(
        (discard[:, None] & ~own & (pos[:, None] > last_discard[None, :]))[:, :, None]
        & one_tile[:, None, :],
        0,
    )
    safety = jnp.where(river, 1, jnp.where(after_riichi, 2, jnp.where(cycle, 3, 0)))
    # Find original pon for kakan, latest un-upgraded call remains linked to pon.
    previous_pon = jnp.max(
        jnp.where(
            (pos[None, :] < pos[:, None])
            & (kind[None, :] == 2)
            & (author[None, :] == author[:, None])
            & (tile[None, :] == tile[:, None])
            & valid[None, :],
            pos[None, :],
            -1,
        ),
        -1,
    )
    # DORA links to the k-th kan in public order, independent of reveal timing.
    kan = meld & (kind >= 3)
    kan_positions = jnp.nonzero(kan, size=4, fill_value=0)[0]
    indicator_index = jnp.cumsum(indicator) - 1
    previous_event = jnp.max(
        jnp.where(
            (pos[None, :] < pos[:, None]) & valid[None, :] & (kind[None, :] != 6),
            pos[None, :],
            -1,
        ),
        -1,
    )
    link = jnp.where(
        kind == 5,
        previous_pon,
        jnp.where((kind >= 1) & (kind <= 3), previous_event, -1),
    )
    link = jnp.where(indicator, kan_positions[jnp.clip(indicator_index, 0, 3)], link)
    # Public visibility counts kakan as one added tile, original pon as three.
    m = jnp.stack([kind - 1, tile, called_tile, source, aka], -1)
    m_counts = meld_counts(m)
    m_counts = jnp.where((kind == 5)[:, None], one_tile, m_counts) * meld[:, None]
    visible = jnp.sum(
        one_tile * (discard & (called < 0))[:, None]
        + m_counts
        + one_tile * indicator[:, None],
        0,
    )
    initial = s["initial_indicator"][0]
    visible += jnp.arange(34) == initial
    dora = jnp.sum(
        (jnp.arange(34)[None, :] == dora_from(tile)[:, None]) * indicator[:, None], 0
    )
    dora += jnp.arange(34) == dora_from(initial)
    unseen = 4 - visible - s["hand"]
    fives = jnp.array([4, 13, 22])
    event_red = ((discard | indicator) & (red != 0))[:, None] & (tile[:, None] == fives)
    meld_red = (
        meld[:, None] & (aka != 0)[:, None] & (tile[:, None] // 9 == jnp.arange(3))
    )
    seen_red = (
        s["hand_red"]
        | jnp.any(event_red | meld_red, 0)
        | ((initial == fives) & (s["initial_indicator"][1] != 0))
    )
    unseen_red = jnp.zeros(34, bool).at[fives].set(~seen_red)
    # Lexicographic suit keys. Split the 32-bit hand key into its original
    # components to avoid signed overflow and any dependency on JAX x64.
    h = s["hand"][:27].reshape(3, 9)
    first_meld = jnp.min(
        jnp.where(
            meld[:, None] & (tile[:, None] // 9 == jnp.arange(3)), pos[:, None], 999
        ),
        0,
    )
    first_event = jnp.min(
        jnp.where(
            (discard | meld)[:, None] & (tile[:, None] // 9 == jnp.arange(3)),
            pos[:, None],
            999,
        ),
        0,
    )
    indicators = jnp.concatenate(
        [s["initial_indicator"][None, :], jnp.stack([tile, red], -1)]
    )
    ind_valid = jnp.concatenate([jnp.array([True]), indicator])
    ind_positions = jnp.cumsum(ind_valid) - 1
    indicator_key = jnp.sum(
        jnp.where(
            ind_valid[:, None] & (indicators[:, 0, None] // 9 == jnp.arange(3)),
            (16 + indicators[:, 0, None] % 9) << (5 * (4 - ind_positions[:, None]) + 1),
            0,
        ),
        0,
    )
    indicator_key |= jnp.any(
        ind_valid[:, None]
        & (indicators[:, 1, None] != 0)
        & (indicators[:, 0, None] // 9 == jnp.arange(3)),
        0,
    ).astype(jnp.int32)
    key_columns = [
        -h.sum(-1),
        *[-h[:, i] for i in range(9)],
        -s["hand_red"].astype(jnp.int32),
        first_meld,
        -indicator_key,
        first_event,
        jnp.arange(3),
    ]
    order = jnp.lexsort(jnp.stack(key_columns[::-1]))
    canonical = jnp.argsort(order)
    tile_map = jnp.concatenate(
        [(canonical[:, None] * 9 + jnp.arange(9)).reshape(-1), jnp.arange(27, 34)]
    )
    physical = jnp.argsort(tile_map)
    return dict(
        events=ev,
        valid=valid,
        discard=discard,
        meld=meld,
        indicator=indicator,
        discards=discards,
        last_discard=last_discard,
        declaration=declaration,
        discard_index=discard_index,
        river=river,
        safety=safety,
        link=link,
        visible=visible,
        dora=dora,
        unseen=unseen,
        unseen_red=unseen_red,
        canonical=canonical,
        tile_map=tile_map,
        physical=physical,
        kans=jnp.sum(kan),
        first_cycle=jnp.any(discards == 0),
        call_made=jnp.any(meld),
    )


def canonical_tile(h, tile):
    return jnp.where(tile < 0, tile, h["tile_map"][jnp.maximum(tile, 0)])


def from_fixture(fixture, row, *, variant=None):
    """Read only STATE_* arrays from a reference NPZ, with schema dtypes."""
    return {
        k: np.asarray(fixture["STATE_" + k][row], dtype=v.dtype)
        for k, v in empty_state(variant=variant).items()
    }
