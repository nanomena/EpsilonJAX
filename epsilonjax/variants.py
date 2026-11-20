# SPDX-License-Identifier: GPL-3.0-only
"""Explicit release descriptors; selection never inspects weights or inputs.

Omitting a variant preserves the historical v760 API. 3P always requires
``variant=PRISM_3P`` at load, batch conversion, relation and forward entry points.
"""
from dataclasses import dataclass

from .schema import SCHEMA
from .schema3p import SCHEMA_3P


@dataclass(frozen=True, eq=False)
class Variant:
    name: str
    architecture: str
    head_schema: str
    shape: dict
    schema: dict
    seats: int
    physical_tiles: tuple
    event_capacity: int
    children: tuple
    tensors: int
    parameters: int
    inference_tensors: int
    inference_parameters: int
    roles: tuple
    turn_roles: tuple
    candidate_codes: int
    typed: bool = False

    @property
    def tiles(self):
        return len(self.physical_tiles)

    @property
    def context_tokens(self):
        return 1 + self.seats

    @property
    def fixed_tokens(self):
        return self.context_tokens + self.tiles

    @property
    def metadata(self):
        return dict(architecture=self.architecture, inputSchema=self.schema['inputSchema'],
                    headSchema=self.head_schema, shape=self.shape)


V760 = Variant(
    'v760', 'epsilon-prism-v2', '391be70aa4a7bf7b',
    dict(hidden=256, ffn=512, gate=256, depth=2, frontier=False), SCHEMA,
    4, tuple(range(34)), 112,
    ('stateEmbedding', 'encoder0', 'encoder1', 'finalNorm', 'candidate', 'discardValue', 'gates', 'reading', 'outcome'),
    84, 1_939_604, 66, 1_766_610,
    ('DISCARD', 'RIICHI', 'CALL', 'KAN', 'TSUMO', 'RON', 'KYUSHU', 'PASS'), (3, 4, 6), 109,
)
PRISM_3P = Variant(
    '3p-v413', 'epsilon-prism-v3', '396d676ebb8abdb3',
    dict(hidden=256, ffn=512, gate=512, depth=3,
         typed=dict(tile=768, context=1536, candidate=1024, reread=True)), SCHEMA_3P,
    3, (0, *range(8, 34)), 96,
    ('stateEmbedding', 'encoder0', 'encoder1', 'encoder2', 'finalNorm', 'candidate', 'reread',
     'discardValue', 'gates', 'reading', 'outcome'),
    116, 4_885_999, 98, 4_713_134,
    ('DISCARD', 'RIICHI', 'CALL', 'KAN', 'TSUMO', 'RON', 'KYUSHU', 'NUKI', 'PASS'), (3, 4, 6, 7), 107, True,
)


def require_variant(variant):
    if variant is not V760 and variant is not PRISM_3P:
        raise ValueError('select V760 or PRISM_3P explicitly')
    return variant
