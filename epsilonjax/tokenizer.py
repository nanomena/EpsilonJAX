# Ports Tokenizer, InputSchema and InputWriter, Epsilon 6a3698f.
# Modified 2026-11-16 by EpsilonJAX contributors. GPL-3.0-only.
# Packed exact-feature optimization: 2026-11-18, EpsilonJAX contributors.
"""Engine-neutral state -> static network row. Pure JAX, jit/vmap compatible."""

import jax
import jax.numpy as jnp

from . import actions, features, relations, scoring, shape, state as st
from .batching import guarded


def bf16(x):
    return jnp.asarray(x, jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)


def _transition(s, h, chosen, call_discard, valid, tables=None):
    tables = scoring.shared_tables() if tables is None else tables
    kind = chosen[0]
    is_call = (kind == 1) | (kind == 2)
    is_discard = (kind == 0) | (kind == 6)
    terminal = (kind == 7) | (kind == 8) | (kind == 10)
    c, red, m = actions.apply(s, chosen)
    discarded = jnp.where(
        is_discard, chosen[1], jnp.where(is_call, call_discard[0], -1)
    )
    discard_red = jnp.where(
        is_discard, (chosen[2] == 2) | (chosen[2] == 4), call_discard[1] == 2
    )
    # Calls have an explicit second transition: their post-call discard.
    index = jnp.maximum(call_discard[0], 0)
    red_tile = jnp.array([4, 13, 22]) == index
    remove_red = is_call & jnp.any(red & red_tile) & (discard_red | (c[index] == 1))
    red = red & ~(red_tile & remove_red)
    c = c - ((jnp.arange(34) == index) & is_call)
    fixed = scoring.meld_counts(m).sum(0)
    owned_red = red | jnp.any(
        (m[:, 0] >= 0)[:, None]
        & (m[:, 4] > 0)[:, None]
        & (m[:, 1, None] // 9 == jnp.arange(3)),
        0,
    )
    menzen = jnp.all((m[:, 0] < 0) | (m[:, 0] == 3))
    dora = jnp.sum((c + fixed) * h["dora"]) + owned_red.sum()
    d, ukeire, waits, live, hits = shape.analyze(
        c, jnp.sum(m[:, 0] >= 0), fixed, h["unseen"], tables[0]
    )
    ukeire = ukeire & ~terminal
    waits = waits & ~terminal
    river = h["river"][0] | (jnp.arange(34) == discarded)
    riichi = s["riichi"][0] != 0
    passed = (s["round"][st.TEMPORARY] != 0) | (
        jnp.any(
            (s["legal"][:, 0] == 8) & (jnp.arange(len(s["legal"])) < s["legal_count"])
        )
        & (kind != 8)
    )
    furiten = jnp.where(
        jnp.any(waits & river),
        1,
        jnp.where(
            discarded >= 0,
            jnp.where(riichi & (s["round"][st.TEMPORARY] != 0), 3, 0),
            jnp.where(passed, jnp.where(riichi, 3, 2), 0),
        ),
    )
    declares = kind == 6
    transition_riichi = jnp.where(
        declares,
        jnp.where((h["discards"][0] == 0) & ~h["call_made"], 2, 1),
        s["riichi"][0],
    )
    stance = (transition_riichi != 0).astype(jnp.int32)

    def score_wait(tile):
        return guarded(waits[tile],
            lambda c, m, tile, dora, red, wind, round_wind, riichi, lookup: scoring.score_completed(
                c + (jnp.arange(34) == tile), m, tile, dora, red, wind, round_wind, riichi, tables=lookup),
            jnp.zeros((2, 2, 2, 4), jnp.int32), c, m, tile, h['dora'], owned_red,
            27 + (-s['round'][st.DEALER]) % 4, 27 + s['round'][st.KYOKU] // 4,
            transition_riichi, tables[1])

    scores = jax.vmap(score_wait)(jnp.arange(34))
    block = (furiten == 1) | (furiten == 3)

    def project():
        exact = features.project_waits(s, h, scores, waits, declares, block, stance)
        dama = features.project_waits(s, h, scores, waits, False, block, 0)
        delta = jnp.where(declares, exact[2:] - dama[2:], 0) / jnp.array(
            [1, 1, 10000, 1, 1, 10000]
        )
        return exact / jnp.array([1, 16, 1, 1, 10000, 1, 1, 10000]), delta

    exact, delta = jax.lax.cond(
        jnp.any(waits), project, lambda: (jnp.zeros(8), jnp.zeros(6))
    )
    live_yaku = jnp.sum(
        (scores[:, 0, :, 0, 0] > 0) * h["unseen"][:, None] * waits[:, None], 0
    )
    win_exact, win_category = guarded((kind == 7) | (kind == 8),
        lambda state, history, kind, lookup: features.win_facts(state, history, kind, tables=lookup),
        (jnp.zeros(10), jnp.zeros(4, jnp.int32)), s, h, kind, tables[1])

    def canon(tile):
        return st.canonical_tile(h, tile)

    category = jnp.array(
        [
            kind + 1,
            canon(chosen[1]) + 1,
            chosen[2] + 1,
            jnp.where(is_call, canon(discarded) + 1, 0),
            is_call & discard_red,
            menzen,
            jnp.where(terminal, 0, d[0] + 1),
            jnp.where(terminal, 0, d[1] + 1),
            jnp.where(terminal | jnp.any(m[:, 0] >= 0), 0, d[2] + 1),
            jnp.where(terminal | jnp.any(m[:, 0] >= 0), 0, d[3] + 1),
            ukeire.sum(),
            waits.sum(),
            jnp.where(terminal, 0, furiten),
            dora,
            *list(win_category),
        ]
    )
    scalar = bf16(jnp.concatenate([jnp.array([live / 34]), hits, live_yaku / 16]))
    scalar = jnp.where(terminal, 0, scalar)
    ron_base = scores[:, stance, 0, 0, 0]
    ron_han = scores[:, stance, 0, 0, 1]
    wait_class = jnp.where(
        ron_base > 0,
        jnp.where((ron_han == 0) | (ron_han >= 6), 4, jnp.where(ron_han >= 3, 3, 2)),
        jnp.where(scores[:, stance, 1, 0, 0] > 0, 1, 0),
    )
    tile_codes = 9 + (
        ((c * 2 + ukeire.astype(jnp.int32)) * 5 + jnp.where(waits, wait_class, 0)) * 2
        + (jnp.arange(34) == discarded)
    )
    source = jnp.where(
        (kind >= 1) & (kind <= 3) | (kind == 8), s["round"][st.LAST_SEAT], -1
    )
    codes = jnp.concatenate(
        [
            jnp.array([0]),
            1 + 2 * jnp.arange(4) + (jnp.arange(4) == source),
            tile_codes[h["physical"]],
        ]
    )
    return (
        category.astype(jnp.int32) * valid,
        scalar * valid,
        codes * valid,
        exact * valid,
        delta * valid,
        win_exact * valid,
        d[0],
        live,
    )


def tokenize(s, *, transitions=192, variant=None):
    """One state -> one dense row; static capacities come from array shapes.

    Use jax.jit(tokenize, static_argnames=('transitions',)) or vmap it over
    homogeneous buckets. Full public history is required; it is never truncated.
    """
    if variant is not None:
        from .variants import PRISM_3P, require_variant
        if require_variant(variant) is PRISM_3P:
            from .tokenizer3p import tokenize as sanma_tokenize
            return sanma_tokenize(s, transitions=transitions)
    s = jax.tree.map(jnp.asarray, s)
    tables = scoring.shared_tables()
    h = st.history(s)
    r = s["round"]
    p = h["physical"]
    n_events = len(s["events"])
    fixed = scoring.meld_counts(s["melds"][0]).sum(0)
    current_d, current_u, current_w, _, _ = shape.analyze(
        s["hand"], jnp.sum(s["melds"][0, :, 0] >= 0), fixed, h["unseen"], tables[0]
    )
    thirteen = s["hand"].sum() + 3 * jnp.sum(s["melds"][0, :, 0] >= 0) == 13
    current_u &= thirteen
    current_w &= thirteen
    riichi = s["riichi"][0] != 0
    response = (r[st.KIND] == 1) | (r[st.KIND] == 2)
    ahead = jnp.where(response, (-r[st.LAST_SEAT]) % 4, 4)
    wall = r[st.WALL] - (r[st.KIND] == 2)
    draws = jnp.where(wall < ahead, 0, (wall - ahead) // 4 + 1)
    west = (r[st.KYOKU] >= 7) & (r[st.KYOKU] < 11) & (s["scores"].max() < 30000)
    round_cat = jnp.array(
        [
            r[st.KIND] + 1,
            r[st.KYOKU] // 4 + 1,
            r[st.KYOKU] + 1,
            jnp.minimum(r[st.HONBA], 16),
            jnp.minimum(r[st.KYOTAKU], 16),
            draws,
            h["kans"],
            r[st.WALL] == 0,
            h["first_cycle"],
            h["call_made"],
            west,
            jnp.any(current_w & h["river"][0]),
            (r[st.TEMPORARY] != 0) & ~riichi,
            (r[st.TEMPORARY] != 0) & riichi,
            r[st.LAST],
            r[st.LAST_SEAT] + 1,
            st.canonical_tile(h, r[st.LAST_TILE]) + 1,
            r[st.LAST_RED],
            r[st.RINSHAN],
            r[st.KAN_KIND] + 1,
            r[st.DEFERRED],
        ],
        jnp.int32,
    )
    hand_red = jnp.zeros(34, bool).at[jnp.array([4, 13, 22])].set(s["hand_red"])
    drawn = jnp.where((r[st.LAST] == 1) & (r[st.LAST_SEAT] == 0), r[st.LAST_TILE], -1)
    seat_wind = 27 + (jnp.arange(4) - r[st.DEALER]) % 4
    yakuhai = jnp.where(
        jnp.arange(34)[:, None] >= 31,
        1,
        (jnp.arange(34)[:, None] == seat_wind).astype(jnp.int32)
        + (jnp.arange(34)[:, None] == 27 + r[st.KYOKU] // 4),
    )
    tile_cat = jnp.concatenate(
        [
            jnp.stack(
                [
                    jnp.arange(34) + 1,
                    s["hand"][p],
                    hand_red[p],
                    p == drawn,
                    h["visible"][p],
                    h["unseen"][p],
                    h["dora"][p],
                    h["unseen_red"][p],
                    h["river"][0, p],
                ],
                -1,
            ),
            h["safety"][1:, p].T,
            yakuhai[p],
            jnp.stack([current_w[p], current_u[p]], -1),
        ],
        -1,
    ).astype(jnp.int32)
    ev = h["events"]
    (
        kind,
        author,
        tile,
        red,
        tsumogiri,
        riichi_decl,
        called,
        called_tile,
        source,
        aka,
    ) = ev.T
    is_discard = h["discard"]
    is_indicator = h["indicator"]
    is_meld = h["meld"]
    pos = jnp.arange(n_events)
    decl = h["declaration"][jnp.maximum(author, 0)]
    event_cat = (
        jnp.stack(
            [
                kind + 1,
                jnp.where(is_indicator, 0, author + 1),
                st.canonical_tile(h, tile) + 1,
                jnp.where(is_discard, red, 0),
                jnp.where(is_discard, tsumogiri, 0),
                jnp.where(is_discard, riichi_decl, 0),
                jnp.where(is_discard, called + 1, 0),
                jnp.where(is_meld, st.canonical_tile(h, called_tile) + 1, 0),
                jnp.where(is_meld, source + 1, 0),
                jnp.where(is_meld, aka + 1, 0),
                jnp.where(is_discard, h["discard_index"] + 1, 0),
                ~is_indicator & (decl >= 0) & (decl < pos),
            ],
            -1,
        )
        * h["valid"][:, None]
    )
    rel = jnp.zeros((39 + n_events, 9), jnp.int32).at[0, 2].set(s["event_count"] + 1)
    rel = (
        rel.at[1:5, 1]
        .set(jnp.arange(4) + 1)
        .at[1:5, 3]
        .set(h["declaration"] + 1)
        .at[1:5, 4]
        .set(h["last_discard"] + 1)
    )
    rel = rel.at[5:39, 0].set(jnp.arange(34) + 1).at[5:39, 6:].set(h["safety"][1:, p].T)
    event_rel = (
        jnp.stack(
            [
                st.canonical_tile(h, tile) + 1,
                jnp.where(is_indicator, 0, author + 1),
                pos + 1,
                jnp.where(is_indicator, 0, decl + 1),
                jnp.where(
                    is_indicator, 0, h["last_discard"][jnp.maximum(author, 0)] + 1
                ),
                h["link"] + 1,
                jnp.zeros(n_events, jnp.int32),
                jnp.zeros(n_events, jnp.int32),
                jnp.zeros(n_events, jnp.int32),
            ],
            -1,
        )
        * h["valid"][:, None]
    )
    rel = rel.at[39:].set(event_rel)
    layout = actions.layout(s, transitions)
    empty = lambda: (
        jnp.zeros(18, jnp.int32),
        jnp.zeros(6),
        jnp.zeros(39, jnp.int32),
        jnp.zeros(8),
        jnp.zeros(6),
        jnp.zeros(10),
        jnp.int32(0),
        jnp.int32(0),
    )
    outputs = jax.lax.map(
        lambda args: guarded(args[2], _transition, empty(), s, h, *args, tables),
        (s["legal"][layout["action"]], layout["call_discard"], layout["mask"]),
        batch_size=8,
    )
    cat, scalar, code, exact, delta, win, shanten, live = outputs
    first = layout["columns"][:, 1]
    action_exact = jnp.where(
        (s["legal"][:, 0] == 6)[:, None],
        jnp.pad(delta[first], ((0, 0), (0, 4))),
        win[first],
    )
    row = jnp.array(
        [0, s["event_count"], 0, s["legal_count"], 0, layout["count"], r[st.KIND]]
    )
    return dict(
        ROUND_CATEGORY=round_cat,
        ROUND_SCALAR=bf16(jnp.array([r[st.WALL] / 70])),
        SEAT_CATEGORY=features.seat_facts(s, h),
        SEAT_SCALAR=bf16(
            jnp.stack(
                [s["scores"] / 100000, (s["scores"] - s["scores"][0]) / 10000], -1
            )
        ),
        TILE_CATEGORY=tile_cat,
        EVENT_CATEGORY=event_cat.astype(jnp.int32),
        EVENT_SCALAR=bf16((s["event_count"] - 1 - pos)[:, None] / 128)
        * h["valid"][:, None],
        RELATION=rel,
        RELATION_CODES=relations.codes(rel, relations.tile_relations()),
        TOKEN_MASK=jnp.arange(39 + n_events) < 39 + s["event_count"],
        TRANSITION_CATEGORY=cat,
        TRANSITION_SCALAR=scalar,
        TRANSITION_CODE=code,
        DISCARD_EXACT=exact,
        TRANSITION_MASK=layout["mask"],
        ACTION_COLUMN=layout["columns"],
        ACTION_EXACT=action_exact * layout["action_mask"][:, None],
        ACTION_MASK=layout["action_mask"],
        ROW_COLUMN=row,
        PRIOR=actions.prior(s, layout["columns"], shanten, live),
    )
