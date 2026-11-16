# Ports PolicyRequest -> GreedyAnswer, Epsilon 6a3698f.
# Added 2026-11-16 by EpsilonJAX contributors. GPL-3.0-only.
"""Standalone device policy, from one engine-neutral state to an engine action."""

from typing import NamedTuple
import jax

from .actions import engine_action
from .model import forward_one
from .tokenizer import tokenize


class Decision(NamedTuple):
    scores: jax.Array
    chosen: jax.Array
    engine_action: jax.Array


def decide(params, state, *, transitions=192, bf16=False):
    """jit/vmap compatible; chosen is the legal index, engine_action its opaque ID."""
    row = tokenize(state, transitions=transitions)
    output = forward_one(params, row, bf16=bf16)
    return Decision(output.scores, output.chosen, engine_action(state, output.chosen))
