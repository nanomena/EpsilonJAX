# Ports HandShapeAnalyzer and ShapeTableLoader, Epsilon 6a3698f.
# Modified 2026-11-16 by EpsilonJAX contributors. GPL-3.0-only.
# Packed exact-feature optimization: 2026-11-18, EpsilonJAX contributors.
"""Exact hand distances and improvements through device table gathers.

The shipped v4 table includes ShantenNumber (LGPL-3.0) and Nyanten (MIT)
derived data. See NOTICE and LICENSES. No Java or evaluator is needed at runtime.
"""

from functools import lru_cache, partial
from importlib.resources import files
import struct
import zlib

import jax
import jax.numpy as jnp
import numpy as np
from .precision import enable_x64

ORPHANS = np.array([t >= 27 or t % 9 in (0, 8) for t in range(34)])
POWERS = np.array([5**i for i in range(9)], np.int32)


@lru_cache(maxsize=1)
def load_tables():
    """Read all 16 sections with the upstream header and CRC checks (host I/O)."""
    raw = files("epsilonjax").joinpath("data/hand-shape-v4.bin").read_bytes()
    if struct.unpack_from(">iii", raw) != (0x4D4A4C54, 4, 16):
        raise ValueError("unsupported hand-shape table")
    result, offset = [], 12
    for section in range(1, 17):
        tag, width, count = struct.unpack_from(">iii", raw, offset)
        offset += 12
        expected_width = [4, 1, 1, 1, 1, 1, 2, 2, 4, 4, 4, 4, 8, 8, 8, 8][section - 1]
        if tag != section or width != expected_width or not 0 <= count <= 32_000_000:
            raise ValueError(f"invalid hand-shape section {section}")
        result.append(
            np.frombuffer(raw, dtype=f">u{width}", count=count, offset=offset).astype(
                f"u{width}"
            )
        )
        offset += width * count
    if len(raw) != offset + 8 or struct.unpack_from(">Q", raw, offset)[0] != zlib.crc32(
        raw[:offset]
    ):
        raise ValueError("hand-shape table checksum mismatch")
    return tuple(result)


@jax.jit
def distance(counts, meld_count, tables=None):
    """Return [minimum, standard, chiitoi, kokushi]; leading axes broadcast."""
    dims = load_tables()[0]
    sk, hk, m2, m3, dist = load_tables()[1:6] if tables is None else tables
    c = jnp.asarray(counts, jnp.int32)
    codes = (c[..., :27].reshape(*c.shape[:-1], 3, 9) * jnp.asarray(POWERS)).sum(-1)
    honor = (c[..., 27:] * jnp.asarray(POWERS[:7])).sum(-1)
    keys = jnp.asarray(sk)[jnp.minimum(codes, len(sk) - 1)].astype(jnp.int32)
    h = jnp.asarray(hk)[jnp.minimum(honor, len(hk) - 1)].astype(jnp.int32)
    two = jnp.asarray(m2)[keys[..., 0] * int(dims[0]) + keys[..., 1]].astype(jnp.int32)
    three = jnp.asarray(m3)[two * int(dims[0]) + keys[..., 2]].astype(jnp.int32)
    standard = (
        jnp.asarray(dist)[(three * int(dims[1]) + h) * 5 + 4 - meld_count].astype(
            jnp.int32
        )
        - 1
    )
    pairs = 6 - (c >= 2).sum(-1) + jnp.maximum(0, 7 - (c > 0).sum(-1))
    orphan = jnp.asarray(ORPHANS)
    kokushi = 13 - ((c > 0) & orphan).sum(-1) - jnp.any((c >= 2) & orphan, axis=-1)
    minimum = jnp.where(
        meld_count == 0, jnp.minimum(standard, jnp.minimum(pairs, kokushi)), standard
    )
    return jnp.stack([minimum, standard, pairs, kokushi], -1)


def hit_chances(live, total):
    """Exact one/two/three-draw hit fractions, without serial per-draw control.

    Counts are at most 136. Integer polynomial numerators fit int32; fp64
    division matches Java's double calculation before the final fp32 cast.
    """
    n, k = total, live
    first = k
    second = k * (2 * n - k - 1)
    third = k * (3 * n * n - 3 * n * k + k * k - 6 * n + 3 * k + 2)
    numerators = jnp.stack([first, second, third], -1)
    denominators = jnp.stack([n, n * (n - 1), n * (n - 1) * (n - 2)], -1)
    with enable_x64():
        hits = numerators.astype(jnp.float64) / jnp.maximum(denominators, 1)
        hits = jnp.where((jnp.arange(3) + 1) > n[..., None], (k > 0)[..., None], hits)
        return jnp.where((n > 0)[..., None], hits, 0).astype(jnp.float32)


@jax.jit
@partial(jax.named_call, name='epsilon_shape')
def analyze(counts, meld_count, fixed_counts, unseen, tables=None):
    """One hand -> distances, ukeire[34], waits[34], live count, hits[3]."""
    c = jnp.asarray(counts, jnp.int32)
    d = distance(c, meld_count, tables)
    added = c[None, :] + jnp.eye(34, dtype=jnp.int32)
    # Invalid fifth copies are masked before consumption, and their lookup uses
    # an unchanged hand so that no invalid 0xff table key enters a gather.
    added = jnp.where((c < 4)[:, None], added, c)
    next_min = distance(added, meld_count, tables)[..., 0]
    improving = (
        (next_min < d[0]) & (c + fixed_counts < 4) & (c.sum() + meld_count * 3 != 14)
    )
    waits = improving & (d[0] == 0) & (c.sum() + meld_count * 3 == 13)
    live = jnp.sum(improving * unseen)
    total = jnp.sum(unseen)
    return d, improving, waits, live, hit_chances(live, total)
