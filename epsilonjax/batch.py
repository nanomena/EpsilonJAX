# Ports HostBatch.java, BatchIndex.java and NetworkInputs.java, Epsilon commit 6a3698f.
# Modified 2026-11-16 by EpsilonJAX contributors for static JAX batches. GPL-3.0-only.
"""Lossless HostBatch-to-dense adapter. All indices in a dense row are local."""

import numpy as np

from .variants import V760, require_variant


def from_host(host, *, events=None, transitions=None, actions=None, variant=V760):
    """Pad a Java NPZ mapping to static bucket capacities, preserving action order.

    Scalar fields already contain Java's bf16-rounded values represented as fp32.
    The returned dict is a JAX pytree with leading decision-batch dimension.
    Capacities default to the largest row. Supply explicit capacities for jit reuse.
    """
    variant = require_variant(variant)
    schema, fixed, context = variant.schema, variant.fixed_tokens, variant.context_tokens
    rows = np.asarray(host['ROW_COLUMN'])
    batch_size = len(rows)
    capacities = {
        'EVENT': int(rows[:, 1].max()) if events is None else events,
        'TRANSITION': int(rows[:, 5].max()) if transitions is None else transitions,
        'ACTION': int(rows[:, 3].max()) if actions is None else actions,
    }
    for axis, column in [('EVENT', 1), ('TRANSITION', 5), ('ACTION', 3)]:
        if capacities[axis] < rows[:, column].max():
            raise ValueError(f'{axis} capacity truncates a HostBatch row')
    result = {}
    for name, spec in schema['tensors'].items():
        source = np.asarray(host[name])
        if source.ndim != 2 or source.shape[1] != spec['width']:
            raise ValueError(f'{name} does not match {variant.name} width {spec["width"]}')
        axis = spec['axis']
        if axis == 'ROW':
            result[name] = source.copy()
        elif axis in ('SEAT', 'TILE'):
            result[name] = source.reshape(batch_size, variant.seats if axis == 'SEAT' else variant.tiles, -1).copy()
        elif axis == 'TOKEN':
            target = np.zeros((batch_size, fixed + capacities['EVENT'], spec['width']), source.dtype)
            target[:, :1] = source[:batch_size].reshape(batch_size, 1, -1)
            target[:, 1:context] = source[batch_size:context * batch_size].reshape(batch_size, variant.seats, -1)
            target[:, context:fixed] = source[context * batch_size:fixed * batch_size].reshape(batch_size, variant.tiles, -1)
            for r, row in enumerate(rows):
                start, count = row[:2]
                target[r, fixed:fixed + count] = source[fixed * batch_size + start:fixed * batch_size + start + count]
            result[name] = target
        else:
            column = {'EVENT': 0, 'ACTION': 2, 'TRANSITION': 4}[axis]
            target = np.zeros((batch_size, capacities[axis], spec['width']), source.dtype)
            for r, row in enumerate(rows):
                start, count = row[column:column + 2]
                target[r, :count] = source[start:start + count]
            result[name] = target
    # Java's action table references global packed action/transition positions.
    for r, row in enumerate(rows):
        count = row[3]
        columns = result['ACTION_COLUMN'][r, :count]
        columns[:, 0] = 0
        columns[:, 1] -= row[4]
        columns[:, 4] = np.where(columns[:, 4] >= 0, columns[:, 4] - row[2], -1)
        columns[:, 5] -= row[2]
    slots = fixed + capacities['EVENT']
    result['TOKEN_MASK'] = np.arange(slots)[None, :] < fixed + rows[:, 1, None]
    result['TRANSITION_MASK'] = np.arange(capacities['TRANSITION'])[None, :] < rows[:, 5, None]
    result['ACTION_MASK'] = np.arange(capacities['ACTION'])[None, :] < rows[:, 3, None]
    result['RELATION_CODES'] = np.zeros((batch_size, slots, slots, 2), np.int16)
    original_slots = host['RELATION_CODES'].shape[1]
    result['RELATION_CODES'][:, :original_slots, :original_slots] = host['RELATION_CODES']
    result['PRIOR'] = np.zeros((batch_size, capacities['ACTION']), np.float32)
    result['PRIOR'][:, :host['PRIOR'].shape[1]] = host['PRIOR']
    return result


def to_host(batch, *, variant=V760):
    """Recover every original HostBatch tensor, including its global index columns."""
    variant = require_variant(variant)
    schema, fixed, context = variant.schema, variant.fixed_tokens, variant.context_tokens
    rows = np.asarray(batch['ROW_COLUMN'])
    result = {}
    for name, spec in schema['tensors'].items():
        source = np.asarray(batch[name])
        axis = spec['axis']
        if axis == 'ROW':
            result[name] = source.copy()
        elif axis in ('SEAT', 'TILE'):
            result[name] = source.reshape(-1, spec['width']).copy()
        elif axis == 'TOKEN':
            result[name] = np.concatenate([
                source[:, :1].reshape(-1, spec['width']),
                source[:, 1:context].reshape(-1, spec['width']),
                source[:, context:fixed].reshape(-1, spec['width']),
                np.concatenate([source[r, fixed:fixed + row[1]] for r, row in enumerate(rows)]),
            ])
        else:
            column = {'EVENT': 0, 'ACTION': 2, 'TRANSITION': 4}[axis]
            result[name] = np.concatenate([source[r, :row[column + 1]] for r, row in enumerate(rows)])
    for r, row in enumerate(rows):
        columns = result['ACTION_COLUMN'][row[2]:row[2] + row[3]]
        columns[:, 0] = r
        columns[:, 1] += row[4]
        columns[:, 4] = np.where(columns[:, 4] >= 0, columns[:, 4] + row[2], -1)
        columns[:, 5] += row[2]
    return result
