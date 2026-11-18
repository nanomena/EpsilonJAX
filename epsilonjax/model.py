# Ports TokenEmbedding.java, FieldPack.java, EncoderLayer.java, CandidateLayer.java,
# DiscardValue.java, ValueGraphHead.java, Context.java, RmsNorm.java, PrismNetwork.java,
# Precision.java and Greedy.java, Epsilon 6a3698f.
# Modified 2026-11-16 by EpsilonJAX contributors for JAX inference. GPL-3.0-only.
# Packed exact-feature optimization: 2026-11-18, EpsilonJAX contributors.
"""Prism v760 inference with ordinary einsum attention and static bucket shapes."""

from typing import NamedTuple
from functools import partial

import jax
import jax.numpy as jnp

from .schema import SCHEMA


class Output(NamedTuple):
    scores: jax.Array
    chosen: jax.Array


def _linear(x, weight, bias=None, *, bf16=False):
    dtype = jnp.bfloat16 if bf16 else jnp.float32
    # Both GEMM operands round to compute precision. Accumulate and add the
    # compute-precision bias in fp32, then round the result once (Context.java).
    result = jnp.einsum('...i,oi->...o', x.astype(dtype), weight.astype(dtype),
                        preferred_element_type=jnp.float32, precision=jax.lax.Precision.HIGHEST)
    if bias is not None:
        result = result + bias.astype(dtype).astype(jnp.float32)
    return result.astype(dtype)


def _norm(x, gain, *, bf16=False):
    values = x.astype(jnp.float32)
    result = values * jax.lax.rsqrt(jnp.mean(values * values, axis=-1, keepdims=True) + 1e-5)
    return (result * gain).astype(jnp.bfloat16 if bf16 else jnp.float32)


def _silu(x):
    values = x.astype(jnp.float32)
    return (values * jax.nn.sigmoid(values)).astype(x.dtype)


def _pack(category, table, kind, *scalars, bf16=False):
    layout = SCHEMA[kind]
    dtype = jnp.bfloat16 if bf16 else jnp.float32
    ids = category[..., jnp.array(layout['embedded'])].astype(jnp.int32)
    embedded = table.astype(dtype)[ids + jnp.array(layout['offsets'])]
    flags = category[..., jnp.array(layout['flags'])].astype(dtype)
    width = len(layout['embedded']) * table.shape[1]
    return jnp.concatenate([embedded.reshape(*category.shape[:-1], width), flags,
                            *[x.astype(dtype) for x in scalars]], axis=-1)


def _ffn(x, p, *, bf16=False):
    hidden = _linear(_norm(x, p['ffnNorm'], bf16=bf16), p['up'], p['upBias'], bf16=bf16)
    return x + _linear(_silu(hidden), p['down'], p['downBias'], bf16=bf16)


def relation_bias(codes, table):
    """Decode the seven four-bit segments in Java's two signed int16 words."""
    words = codes.astype(jnp.uint16).astype(jnp.int32)
    bias = jnp.zeros((*codes.shape[:-1], 8), jnp.float32)
    for segment in range(7):
        index = 16 * segment + ((words[..., segment // 4] >> (4 * (segment % 4))) & 15)
        bias = bias + table[index]
    return jnp.moveaxis(bias, -1, -3)


def _encoder(tokens, mask, codes, p, queries, *, bf16=False):
    normalized = _norm(tokens, p['attentionNorm'], bf16=bf16)
    query = _linear(normalized[:queries], p['qkv'][:128], p['qkvBias'][:128], bf16=bf16)
    memory = _linear(normalized, p['qkv'][128:], p['qkvBias'][128:], bf16=bf16)
    q = query.astype(jnp.float32).reshape(queries, 8, 16)
    k, v = jnp.split(memory.astype(jnp.float32), 2, axis=-1)
    k, v = k.reshape(-1, 8, 16), v.reshape(-1, 8, 16)
    logits = jnp.einsum('ihd,jhd->hij', q, k, precision=jax.lax.Precision.HIGHEST) * 0.25
    logits = logits + relation_bias(codes[:queries], p['relation'])
    probabilities = jax.nn.softmax(jnp.where(mask[None, None, :], logits, -jnp.inf), axis=-1)
    attended = jnp.einsum('hij,jhd->ihd', probabilities, v,
                          precision=jax.lax.Precision.HIGHEST).reshape(queries, 128).astype(tokens.dtype)
    residual = tokens[:queries] + _linear(attended, p['output'], p['outputBias'], bf16=bf16)
    return _ffn(residual, p, bf16=bf16)


def _candidate(states, batch, p, *, bf16=False):
    category = batch['TRANSITION_CATEGORY']
    packed = _pack(category, p['table'], 'TRANSITION', batch['TRANSITION_SCALAR'],
                   batch['DISCARD_EXACT'], bf16=bf16)
    tile = jnp.where(category[:, 3] > 0, category[:, 3], category[:, 1]).astype(jnp.int32)
    tile_states = states[4 + jnp.maximum(tile, 1)] * (tile > 0)[:, None]
    start = _linear(packed, p['project'], p['projectBias'], bf16=bf16)
    start = start + _linear(tile_states, p['tileEntry'], bf16=bf16)
    query = _linear(_norm(start, p['queryNorm'], bf16=bf16), p['query'], p['queryBias'], bf16=bf16)
    q = query.astype(jnp.float32).reshape(-1, 8, 16)
    memory = _linear(states, p['keyValue'], p['keyValueBias'], bf16=bf16).astype(jnp.float32)
    k, v = [x.reshape(39, 8, 16) for x in jnp.split(memory, 2, axis=-1)]
    codes = batch['TRANSITION_CODE'].astype(jnp.int32)
    code_key = p['codeKey'][codes].reshape(-1, 39, 8, 16)
    code_value = p['codeValue'][codes].reshape(-1, 39, 8, 16)
    logits = (jnp.einsum('thd,jhd->thj', q, k, precision=jax.lax.Precision.HIGHEST)
              + jnp.einsum('thd,tjhd->thj', q, code_key, precision=jax.lax.Precision.HIGHEST)) * 0.25
    probabilities = jax.nn.softmax(logits, axis=-1)
    attended = (jnp.einsum('thj,jhd->thd', probabilities, v, precision=jax.lax.Precision.HIGHEST)
                + jnp.einsum('thj,tjhd->thd', probabilities, code_value, precision=jax.lax.Precision.HIGHEST))
    attended = attended.reshape(-1, 128).astype(start.dtype)
    residual = start + _linear(attended, p['output'], p['outputBias'], bf16=bf16)
    return _ffn(residual, p, bf16=bf16)


def _aggregate(z, values, mask):
    """Masked softmax(B/0.01) pooling. Empty padding produces zero vectors."""
    logits = jnp.where(mask, values / 0.01, -1e30)
    weights = jax.nn.softmax(logits, axis=-1) * mask
    return jnp.einsum('...t,th->...h', weights, z.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST)


def value_head(params, batch, z, states, *, bf16=False):
    """Structured B/Delta head, exposed for isolated composition checks."""
    p = params['discardValue']
    units = _linear(_norm(z, p['norm'], bf16=bf16), p['hidden'], p['hiddenBias'], bf16=bf16)
    values = jnp.sum(_silu(units.astype(jnp.float32)) * p['output'], axis=-1)
    values = values + jnp.sum(batch['DISCARD_EXACT'] * p['exact'], axis=-1)
    columns = batch['ACTION_COLUMN']
    role = columns[:, 3]
    representative = columns[:, 5]
    first = columns[representative, 1]
    count = columns[representative, 2]
    transition = jnp.arange(z.shape[0])
    membership = (transition[None, :] >= first[:, None]) & (transition[None, :] < (first + count)[:, None])
    membership = membership & batch['ACTION_MASK'][:, None] & batch['TRANSITION_MASK'][None, :]
    chosen = _aggregate(z, values, membership)
    representative_discard = (role == 0) & (representative == jnp.arange(role.size)) & batch['ACTION_MASK']
    discard_mask = jnp.any(representative_discard[:, None] & (first[:, None] == transition[None, :]), axis=0)
    bar = _aggregate(z, values, discard_mask)
    base_action = jnp.maximum(columns[:, 4], 0)
    base_first = first[base_action]
    base = z[base_first].astype(jnp.float32)
    turn_gate = (role == 3) | (role == 4) | (role == 6)
    base = jnp.where(turn_gate[:, None], bar, base)
    p = params['gates']
    gate_input = jnp.concatenate([_norm(chosen, p['norm'], bf16=bf16),
                                  _norm(base, p['norm'], bf16=bf16),
                                  jnp.broadcast_to(states[0], chosen.shape)], axis=-1)
    units = _linear(gate_input, p['hidden'], p['hiddenBias'], bf16=bf16).astype(jnp.float32)
    kind = jnp.clip(role - 1, 0, 5)
    exact = batch['ACTION_EXACT']
    units = units + p['kindOffset'][kind] + jnp.sum(p['exactProjection'][kind] * exact[:, None, :], axis=-1)
    delta = jnp.sum(_silu(units) * p['output'][kind], axis=-1) + p['outputBias'][kind]
    delta = delta + jnp.sum(exact * p['exactOutput'][kind], axis=-1)
    scores = jnp.where(role == 0, values[first], 0.0)
    scores = scores + jnp.where(role == 1, values[base_first] + delta, 0.0)
    scores = scores + jnp.where((role == 2) | (role == 5), delta, 0.0)
    pivot_mask = ((role == 0) | (role == 1)) & batch['ACTION_MASK']
    peak = jnp.max(jnp.where(pivot_mask, scores, -1e30))
    peak = jnp.where(jnp.any(pivot_mask), peak, 0.0)
    scores = scores + jnp.where(turn_gate, peak + delta, 0.0)
    return jnp.where(batch['ACTION_MASK'], scores, 0.0)


def greedy(scores, prior, mask):
    """Java Greedy.argmax order, including exact ties and NaN comparisons."""
    scores, prior, mask = map(jnp.asarray, (scores, prior, mask))
    def compare(best, candidate):
        same_score = scores[candidate] == scores[best]
        same_prior = prior[candidate] == prior[best]
        higher = jnp.where(same_score,
                           (prior[candidate] > prior[best]) | (same_prior & (candidate < best)),
                           scores[candidate] > scores[best])
        return jnp.where(mask[candidate] & higher, candidate, best), None

    # Legal actions occupy a contiguous prefix, so Java always initializes at 0.
    best, _ = jax.lax.scan(compare, jnp.int32(0), jnp.arange(1, scores.size, dtype=jnp.int32))
    return best


@partial(jax.named_call, name='epsilon_network')
def forward_one(params, batch, *, bf16=False):
    """One decision, without the leading batch axis. Suitable for external vmap."""
    params = jax.tree.map(jnp.asarray, params)
    batch = jax.tree.map(jnp.asarray, batch)
    p = params['stateEmbedding']
    tokens = []
    for kind, suffix in [('ROUND', 'G'), ('SEAT', 'P'), ('TILE', 'T'), ('EVENT', 'E')]:
        category = batch[kind + '_CATEGORY']
        if kind == 'ROUND':
            category = category[None, :]
        scalars = [] if kind == 'TILE' else [batch[kind + '_SCALAR']]
        if kind == 'ROUND':
            scalars = [scalars[0][None, :]]
        packed = _pack(category, p['table' + suffix], kind, *scalars, bf16=bf16)
        embedded = _linear(packed, p['project' + suffix], p['project' + suffix + 'Bias'], bf16=bf16)
        if kind == 'EVENT':
            embedded = embedded * batch['TOKEN_MASK'][39:, None]
        tokens.append(embedded)
    tokens = jnp.concatenate(tokens, axis=0)
    for layer, queries in [(0, tokens.shape[0]), (1, 39)]:
        tokens = _encoder(tokens, batch['TOKEN_MASK'], batch['RELATION_CODES'],
                          params['encoder' + str(layer)], queries, bf16=bf16)
    states = _norm(tokens, params['finalNorm']['gain'], bf16=bf16)
    z = _candidate(states, batch, params['candidate'], bf16=bf16)
    scores = value_head(params, batch, z, states, bf16=bf16)
    return Output(scores, greedy(scores, batch['PRIOR'], batch['ACTION_MASK']))


def forward(params, batch, *, bf16=False):
    """Return per-action fp32 scores and legal-action indices for a dense batch.

    Use ``jax.jit(forward, static_argnames=('bf16',))`` to compile bucket shapes.
    bf16=True follows Context.java's compute rounding, with fp32 attention,
    normalization statistics, aggregation and B/Delta/s arithmetic.
    """
    return jax.vmap(lambda row: forward_one(params, row, bf16=bf16))(batch)
