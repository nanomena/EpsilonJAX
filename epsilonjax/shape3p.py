# SPDX-License-Identifier: GPL-3.0-only
# Ports ShapeTables/ShapeAnalyzer at Epsilon c3b4683, 2026-11-20.
"""The pinned eleven-section resource, including terminal-only manzu keys.

Decompositions are decoded from this resource as well; no v760 table is used.
The expanded scoring view has the same arithmetic fields as scoring.py.
"""
from functools import lru_cache
from importlib.resources import files
import gzip
import hashlib
import struct

import jax
import jax.numpy as jnp
import numpy as np

from .shape import ORPHANS, POWERS, hit_chances

SHA256 = "05932e2f66903a9395dd1b5ca7d65d60d058b9f5d1a8bcf0a7bb79c7776236b4"
PHYSICAL = (0, *range(8, 34))


@lru_cache(maxsize=1)
def load_tables():
    compressed = files("epsilonjax").joinpath("data/hand-shape-3p.bin").read_bytes()
    if hashlib.sha256(compressed).hexdigest() != SHA256:
        raise ValueError("3P shape resource SHA-256 mismatch")
    raw = gzip.decompress(compressed)
    result, offset = [], 0
    for width in (1, 1, 1, 1, 1, 1, 2, 2, 4, 1, 1):
        count = struct.unpack_from(">i", raw, offset)[0]
        offset += 4
        if count < 0 or offset + width * count > len(raw):
            raise ValueError("invalid 3P shape section")
        result.append(np.frombuffer(raw, dtype=f">u{width}", count=count,
                                    offset=offset).astype(f"u{width}"))
        offset += width * count
    if offset != len(raw):
        raise ValueError("trailing 3P shape bytes")
    sk, hk, mk, two, three, dist, ss, hs, first, pair, meld = result
    ns, nh = max(int(sk.max()), int(mk.max())) + 1, int(hk.max()) + 1
    lengths = (5**9, 5**7, 25, ns*ns, (int(two.max())+1)*ns,
               (int(three.max())+1)*nh*5, 5**9, 5**7,
               max(int(ss.max()), int(hs.max()))+2, int(first[-1]), int(first[-1])*4)
    if tuple(map(len, result)) != lengths or np.any(first[1:] < first[:-1]):
        raise ValueError("3P shape dimensions disagree with ShapeTables")
    return tuple(result)


@lru_cache(maxsize=1)
def shared_tables():
    """Distance leaves and a lossless decoded scoring view of the new resource."""
    sk, hk, mk, two, three, dist, ss, hs, first, pair, meld = load_tables()
    p = pair.view(np.int8).astype(np.int32)
    m = meld.view(np.int8).astype(np.int32).reshape(-1, 4)
    # [pair, sequence mask, triplet mask, reserved, sequences, concealed
    # triplets, identical sequence pairs, outside, terminals, triplet fu,
    # nine winning-placement masks]. Scoring uses the same view for all blocks.
    patterns = np.zeros((len(p), 19), np.int32)
    patterns[:, 0] = p
    for i in range(len(p)):
        runs = [int(x)-9 for x in m[i] if x >= 9]
        trips = [int(x) for x in m[i] if 0 <= x < 9]
        patterns[i, 1] = sum(1 << x for x in set(runs))
        patterns[i, 2] = sum(1 << x for x in trips)
        patterns[i, 4:10] = (len(runs), len(trips),
            sum(runs.count(x)//2 for x in set(runs)),
            all(x in (0, 6) for x in runs) and all(x in (0, 8) for x in trips),
            all(x in (0, 6) for x in runs) and all(x in (0, 8) for x in trips),
            sum(8 if x in (0, 8) else 4 for x in trips))
        if p[i] >= 0:
            patterns[i, 10+p[i]] |= 1
        for x in trips:
            patterns[i, 10+x] |= 2
        for x in runs:
            patterns[i, 10+x] |= 1 << (4 if x == 6 else 2)
            patterns[i, 11+x] |= 1 << 3
            patterns[i, 12+x] |= 1 << (4 if x == 0 else 2)
    # Honor triplets are all outside and have 8 fu, including ranks 2..7.
    honor_patterns = patterns.copy()
    honor_patterns[:, 7] = 1
    honor_patterns[:, 8] = patterns[:, 5] == 0
    honor_patterns[:, 9] = patterns[:, 5] * 8
    count = first[1:] - first[:-1]
    if np.any(count > 4) or np.any(count[hs] > 1):
        raise ValueError('3P decomposition Cartesian bound exceeded')
    ranges = (first[:-1] << np.uint32(5)) | count
    has_pair = np.zeros(len(count), bool)
    nonempty = count > 0
    has_pair[nonempty] = p[first[:-1][nonempty]] >= 0
    ranges |= has_pair.astype(np.uint32) << np.uint32(31)
    return (sk, hk, mk, two, three, dist), (ss, hs, ranges, ranges, patterns, honor_patterns)


@jax.jit
def distance(counts, meld_count, tables=None):
    sk, hk, mk, two, three, dist = shared_tables()[0] if tables is None else tables
    ns = max(int(load_tables()[0].max()), int(load_tables()[2].max())) + 1
    nh = int(load_tables()[1].max()) + 1
    c = jnp.asarray(counts, jnp.int32)
    codes = (c[..., :27].reshape(*c.shape[:-1], 3, 9) * jnp.asarray(POWERS)).sum(-1)
    keys = jnp.asarray(sk)[jnp.minimum(codes, len(sk)-1)].astype(jnp.int32)
    keys = keys.at[..., 0].set(jnp.asarray(mk)[c[..., 0] + 5*c[..., 8]])
    honor = (c[..., 27:] * jnp.asarray(POWERS[:7])).sum(-1)
    h = jnp.asarray(hk)[honor].astype(jnp.int32)
    merged = jnp.asarray(two)[keys[..., 0]*ns + keys[..., 1]].astype(jnp.int32)
    merged = jnp.asarray(three)[merged*ns + keys[..., 2]].astype(jnp.int32)
    standard = jnp.asarray(dist)[(merged*nh+h)*5+4-meld_count].astype(jnp.int32)-1
    pairs = 6-(c >= 2).sum(-1)+jnp.maximum(0, 7-(c > 0).sum(-1))
    kokushi = 13-((c > 0) & jnp.asarray(ORPHANS)).sum(-1)-jnp.any((c >= 2) & ORPHANS, -1)
    minimum = jnp.where(meld_count == 0, jnp.minimum(standard, jnp.minimum(pairs, kokushi)), standard)
    return jnp.stack([minimum, standard, pairs, kokushi], -1)


@jax.jit
def analyze(counts, meld_count, fixed_counts, unseen, tables=None, nuki=0):
    c = jnp.asarray(counts, jnp.int32)
    d = distance(c, meld_count, tables)
    added = jnp.where((c < 4)[:, None], c[None, :] + jnp.eye(34, dtype=jnp.int32), c)
    # Absent man tiles never enter the restricted-man evaluator.
    present = jnp.zeros(34, bool).at[jnp.array(PHYSICAL)].set(True)
    added = jnp.where(present[:, None], added, c)
    next_min = distance(added, meld_count, tables)[..., 0]
    owned = c + fixed_counts + (jnp.arange(34) == 30)*nuki
    improving = present & (next_min < d[0]) & (owned < 4) & (c.sum()+3*meld_count != 14)
    waits = improving & (d[0] == 0) & (c.sum()+3*meld_count == 13)
    live = jnp.sum(improving*unseen)
    return d, improving, waits, live, hit_chances(live, jnp.sum(unseen))
