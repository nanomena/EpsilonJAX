# SPDX-License-Identifier: GPL-3.0-only
# Ports prism3p/input/InputSchema.java and model/FieldPack.java, Epsilon c3b4683.
"""Static 3P namespaces. Independently checked against Export3P's schema.json."""


def _pack(vocabularies, flags):
    offsets, offset = [], 0
    for width in vocabularies:
        offsets.append(offset)
        offset += width
    embedded = [i for i in range(len(vocabularies)) if i not in flags]
    return dict(embedded=embedded, flags=list(flags), offsets=[offsets[i] for i in embedded])


SCHEMA_3P = {
    'ROUND': _pack((6, 4, 10, 17, 17, 20, 5, 2, 2, 2, 2, 2, 2, 2, 5, 4, 28, 2, 2, 4, 2),
                   (7, 8, 9, 10, 11, 12, 13, 17, 18, 20)),
    'SEAT': _pack((4, 4, 4, 4, 2, 2, 2, 5, 5, 5, 68, 6, 5, 2, 27, 2, 15, 15, 15, 15, 15),
                  (4, 5, 6, 13, 15)),
    'TILE': _pack((28, 5, 2, 2, 5, 5, 6, 2, 2, 4, 4, 3, 3, 3, 2, 2),
                  (2, 3, 7, 8, 14, 15)),
    'EVENT': _pack((8, 4, 28, 2, 2, 2, 4, 28, 4, 5, 68, 2), (3, 4, 5, 11)),
    'TRANSITION': _pack((12, 28, 6, 28, 2, 2, 8, 10, 8, 15, 28, 14, 4, 27, 14, 12, 13, 6), (4, 5)),
    'inputSchema': 'f22b982987b2d084',
    'tensors': {
        'ROUND_CATEGORY': dict(axis='ROW', element='U8', width=21),
        'ROUND_SCALAR': dict(axis='ROW', element='BF16', width=1),
        'SEAT_CATEGORY': dict(axis='SEAT', element='U8', width=21),
        'SEAT_SCALAR': dict(axis='SEAT', element='BF16', width=2),
        'TILE_CATEGORY': dict(axis='TILE', element='U8', width=16),
        'EVENT_CATEGORY': dict(axis='EVENT', element='U8', width=12),
        'EVENT_SCALAR': dict(axis='EVENT', element='BF16', width=1),
        'RELATION': dict(axis='TOKEN', element='U8', width=8),
        'TRANSITION_CATEGORY': dict(axis='TRANSITION', element='U8', width=18),
        'TRANSITION_SCALAR': dict(axis='TRANSITION', element='BF16', width=6),
        'TRANSITION_CODE': dict(axis='TRANSITION', element='U8', width=31),
        'DISCARD_EXACT': dict(axis='TRANSITION', element='FP32', width=8),
        'ACTION_COLUMN': dict(axis='ACTION', element='I32', width=6),
        'ACTION_EXACT': dict(axis='ACTION', element='FP32', width=9),
        'ROW_COLUMN': dict(axis='ROW', element='I32', width=7),
    },
}
