# SPDX-License-Identifier: GPL-3.0-only
"""Packed conditional jobs, following AlphaJongJAX 4f6fd3c batching.guarded.

Immutable lookup leaves have in_axes=None; no predicate selects a B x table
operand. The device loop visits only active fixed-size chunks, including tail.
"""
import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap


def guarded(enabled, function, zero, *args, chunk_size=8):
    @custom_vmap
    def run(predicate, *operands):
        return jax.lax.cond(predicate, lambda: function(*operands), lambda: zero)

    @run.def_vmap
    def batch_rule(axis_size, in_batched, predicate, *operands):
        predicate_batched, *arg_batched = in_batched
        if not predicate_batched:
            predicate = jnp.broadcast_to(predicate, (axis_size,))
        axes = jax.tree.map(lambda flag: 0 if flag else None, tuple(arg_batched))
        chunk = min(axis_size, chunk_size)
        capacity = (axis_size + chunk - 1) // chunk * chunk
        count = predicate.sum()
        indices = jnp.nonzero(predicate, size=capacity, fill_value=0)[0]
        output = jax.tree.map(lambda value: jnp.broadcast_to(value, (axis_size, *jnp.shape(value))), zero)

        def block(carry):
            offset, output = carry
            rows = jax.lax.dynamic_slice_in_dim(indices, offset, chunk)
            present = jnp.arange(chunk) + offset < count
            values = jax.tree.map(lambda value, batched: value[rows] if batched else value,
                                  operands, tuple(arg_batched))
            result = jax.vmap(function, in_axes=axes)(*values)
            writes = jnp.where(present, rows, axis_size)
            output = jax.tree.map(lambda old, new: old.at[writes].set(new, mode='drop'), output, result)
            return offset + chunk, output

        _, output = jax.lax.while_loop(lambda carry: carry[0] < count, block, (jnp.int32(0), output))
        return output, jax.tree.map(lambda _: True, output)

    return run(enabled, *args)
