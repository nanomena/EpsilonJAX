# Ports PolicyRequest -> GreedyAnswer, Epsilon 6a3698f.
# Added 2026-11-16 by EpsilonJAX contributors. GPL-3.0-only.
# Packed exact-feature optimization: 2026-11-18, EpsilonJAX contributors.
"""Standalone device policy, from one engine-neutral state to an engine action."""

from typing import NamedTuple
from functools import partial
import jax
import jax.numpy as jnp

from .actions import engine_action, layout, played_index
from .variants import V760
from .model import forward_one
from .tokenizer import tokenize

MAX_TRANSITIONS = 352  # 32 legal rows, at most 11 post-call physical discards.
TRANSITION_BUCKETS = (32, 64, 128, 192, MAX_TRANSITIONS)


class Decision(NamedTuple):
    scores: jax.Array
    chosen: jax.Array
    engine_action: jax.Array
    transition_count: jax.Array
    transition_capacity: jax.Array


def decide(params, state, *, transitions=192, bf16=False, variant=V760):
    """jit/vmap compatible; chosen is raw greedy, 3P engine_action applies twins."""
    row = tokenize(state, transitions=transitions, variant=variant)
    output = forward_one(params, row, bf16=bf16, variant=variant)
    played = played_index(state, output.chosen, variant=variant)
    return Decision(output.scores, output.chosen, engine_action(state, played),
                    row['ROW_COLUMN'][5], jnp.int32(transitions))


@partial(jax.named_call, name='epsilon_transition_layout')
def transition_count(state, *, variant=V760):
    """The exact shared layout count, without constructing features or padding."""
    return layout(state, 0, variant=variant)['count']


def transition_bucket(count, buckets=TRANSITION_BUCKETS):
    """Smallest fitting static capacity; an overflow is explicit in Decision."""
    return jnp.minimum(jnp.sum(count > jnp.asarray(buckets)), len(buckets) - 1).astype(jnp.int32)


def decide_batch(params, states, *, active=None, buckets=TRANSITION_BUCKETS, bf16=False, variant=V760):
    """One scalar bucket switch around vmap, never a vmapped switch.

    The row maximum is taken only over actual active jobs. All branches return
    the same action-shaped result, so the caller keeps one compiled program.
    The largest default bucket covers the default 32-action domain, not a measured
    corpus maximum. Counts/capacities are returned for device-side validation.
    """
    if not buckets or tuple(sorted(set(buckets))) != tuple(buckets) or buckets[0] < 1:
        raise ValueError('Transition buckets must be positive, unique and increasing.')
    if buckets[-1] < 11 * states['legal'].shape[1]:
        raise ValueError('The final transition bucket must cover 11 slots per legal row.')
    counts = jax.vmap(partial(transition_count, variant=variant))(states)
    if active is None:
        active = jnp.ones(counts.shape, bool)
    index = transition_bucket(jnp.max(jnp.where(active, counts, 0)), buckets)
    branches = tuple(jax.vmap(partial(decide, transitions=capacity, bf16=bf16, variant=variant), in_axes=(None, 0))
                     for capacity in buckets)
    return jax.lax.switch(index, branches, params, states)
