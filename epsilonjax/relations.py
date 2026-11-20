# Ports RelationClass.java, KoutaChan/Epsilon commit 6a3698f.
# Modified 2026-11-16 by EpsilonJAX contributors for JAX code verification. GPL-3.0-only.
"""Recompute Java's relation words from exported attributes and tile-relation IDs."""

import jax.numpy as jnp

from .variants import V760, require_variant


def tile_relations(*, variant=V760):
    """MahjongTileRelation.java's 23 physical/canonical tile-pair classes."""
    variant = require_variant(variant)
    tiles = jnp.array(variant.physical_tiles)
    q, k = tiles[:, None], tiles[None, :]
    delta = k-q
    return jnp.where(q==k,0,jnp.where((q<27)&(k<27),
        jnp.where(q//9==k//9,jnp.where(delta<0,delta+9,delta+8),
                  jnp.where(q%9==k%9,17,18)),
        jnp.where((q<27)|(k<27),22,jnp.where((q<31)&(k<31),19,
                  jnp.where((q>=31)&(k>=31),20,21)))))


def codes(attributes, tile_relations, *, variant=V760):
    """One row [S,relation_width] -> [S,S,2] int16; jit/external-vmap compatible."""
    variant = require_variant(variant)
    attributes = jnp.asarray(attributes, jnp.int32)
    tile_relations = jnp.asarray(tile_relations, jnp.int32).reshape(variant.tiles, variant.tiles)
    count = attributes.shape[0]
    types = jnp.where(jnp.arange(count) < 1, 0,
                      jnp.where(jnp.arange(count) < variant.context_tokens, 1,
                                jnp.where(jnp.arange(count) < variant.fixed_tokens, 2, 3)))
    tq, tk = types[:, None], types[None, :]
    tile, owner, event, riichi, discard, link = [attributes[:, i] for i in range(6)]
    tile_q, tile_k = tile[:, None], tile[None, :]
    relation = tile_relations[jnp.maximum(tile_q - 1, 0), jnp.maximum(tile_k - 1, 0)]
    both_tiles = (tile_q > 0) & (tile_k > 0)
    first = jnp.where(both_tiles & (relation < 15), relation + 1, 0)
    second = jnp.where(both_tiles & (relation >= 15), relation - 14, 0)
    oq, ok = owner[:, None], owner[None, :]
    seat = (jnp.where((oq > 0) & (ok > 0), 1 + (ok - oq) % variant.seats, 0)
            + jnp.where((oq == 0) & (ok > 0), variant.seats + ok, 0)
            + jnp.where((oq > 0) & (ok == 0), 2 * variant.seats + oq, 0))
    eq, ek = event[:, None], event[None, :]
    rk, dq = riichi[None, :], discard[:, None]

    def phase(number):
        return (rk > 0) * (1 + (number >= rk).astype(jnp.int32) + (number > rk).astype(jnp.int32))

    riichi_code = (jnp.where(tk == 3, 1 + phase(ek) + 4 * ((dq > 0) & (ek > dq)), 0)
                   + jnp.where((tq == 3) & (tk == 1), 9 + phase(eq), 0))
    both_events = (tq == 3) & (tk == 3)
    delta = ek - eq
    magnitude = jnp.abs(delta)
    step = sum((magnitude >= bound).astype(jnp.int32) for bound in [1, 2, 4, 8])
    age = attributes[0, 2] - ek
    age_step = 10 + sum((age >= bound).astype(jnp.int32) for bound in [5, 9, 17])
    time = jnp.where(both_events, 5 + jnp.sign(delta) * step, 0)
    time = time + jnp.where((tq != 3) & (tk == 3), age_step, 0)
    forward = (link[:, None] > 0) & (link[:, None] == ek)
    backward = (link[None, :] > 0) & (link[None, :] == eq) & ~forward
    safety = (both_events & forward).astype(jnp.int32) + 2 * (both_events & backward)
    for opponent in range(variant.seats - 1):
        safe = attributes[:, 6 + opponent]
        safety = safety + jnp.where((tq == 1) & (tk == 2) & (oq == opponent + 2), 3 + safe[None, :], 0)
        safety = safety + jnp.where((tq == 2) & (tk == 1) & (ok == opponent + 2), 7 + safe[:, None], 0)
    low = 4 * tq + tk + (first << 4) + (second << 8) + (seat << 12)
    high = riichi_code + (time << 4) + (safety << 8)
    return jnp.stack([low, high], axis=-1).astype(jnp.int16)
