# Ports HandScoreEvaluator, WinningHandFacts, DecompositionFacts, YakuRules,
# FuCalculator and ScoreMath, Epsilon 6a3698f.
# Modified 2026-11-16 by EpsilonJAX contributors. GPL-3.0-only.
# Packed exact-feature optimization: 2026-11-18, EpsilonJAX contributors.
"""Visible-dora scoring by table decompositions, entirely on the JAX device.

score_completed returns [dama/declared, ron/tsumo, plain/red, (base,han,fu,yakuman)].
The 4 x 4 x 4 x 1 Cartesian product covers every local decomposition; invalid
products and impossible winning placements are masked, never truncated.
"""

from functools import lru_cache, partial
import jax
import jax.numpy as jnp
import numpy as np

from .shape import load_tables, POWERS, ORPHANS
from .variants import V760, PRISM_3P, require_variant


@lru_cache(maxsize=1)
def _patterns():
    t = load_tables()
    result = []
    for patterns, waits, features in [(t[10], t[12], t[14]), (t[11], t[13], t[15])]:
        fields = [((patterns >> 20) & 15).astype(np.int32) - 1]
        fields += [
            ((features >> s) & mask).astype(np.int32)
            for s, mask in [
                (0, 127),
                (7, 511),
                (16, 7),
                (19, 7),
                (22, 7),
                (25, 3),
                (27, 1),
                (28, 1),
                (29, 63),
            ]
        ]
        fields += [((waits >> (i * 5)) & 31).astype(np.int32) for i in range(9)]
        result.append(np.stack(fields, -1))
    return tuple(result)


@lru_cache(maxsize=1)
def shared_tables():
    """Small dtype-preserving leaves, shared explicitly across conditional jobs."""
    tables = load_tables()
    return tuple(tables[1:6]), (*tables[6:10], *_patterns())


def meld_counts(melds):
    """[...,4,5] type/base/called/source/aka -> [...,4,34] tile counts."""
    kind, base = melds[..., 0], melds[..., 1]
    tile = jnp.arange(34)
    sequence = (tile >= base[..., None]) & (tile <= base[..., None] + 2)
    return (
        jnp.where(
            (kind == 0)[..., None],
            sequence.astype(jnp.int32),
            (tile == base[..., None]) * jnp.where(kind >= 2, 4, 3)[..., None],
        )
        * (kind >= 0)[..., None]
    )


def normal_base(han, fu):
    return jnp.where(
        han >= 13,
        8000,
        jnp.where(
            han >= 11,
            6000,
            jnp.where(
                han >= 8,
                4000,
                jnp.where(
                    han >= 6,
                    3000,
                    jnp.where(han >= 5, 2000, jnp.minimum(2000, fu << (han + 2))),
                ),
            ),
        ),
    )


@partial(jax.jit, static_argnames=('variant',))
@partial(jax.named_call, name='epsilon_scoring')
def score_completed(
    counts,
    melds,
    tile,
    dora,
    owned_red,
    seat_wind,
    round_wind,
    riichi=0,
    *,
    ippatsu=False,
    source=0,
    first_draw=False,
    tables=None,
    nuki=0,
    ura_dora=None,
    variant=V760,
):
    """Score 14 effective tiles. source: normal=0, rinshan=1, chankan=2, last=3.

    Owned red is a three-element bool array including fixed melds. The red
    winning-tile variant adds one red to the plain result. Callers mask it unless
    that five is unseen. Observation scoring uses visible indicators; 3P
    standalone callers may supply ura_dora multiplicities for declared stances.
    There is no search or host callback.
    """
    c = jnp.asarray(counts, jnp.int32)
    variant = require_variant(variant)
    if tables is None and variant is PRISM_3P:
        from .shape3p import shared_tables as sanma_tables
        tables = sanma_tables()[1]
    t = (*load_tables()[6:10], *_patterns()) if tables is None else tables
    codes = (c[:27].reshape(3, 9) * jnp.asarray(POWERS)).sum(-1)
    honor = (c[27:] * jnp.asarray(POWERS[:7])).sum()
    states = jnp.concatenate(
        [jnp.asarray(t[0])[codes], jnp.asarray(t[1])[honor][None]]
    ).astype(jnp.int32)
    ranges = jnp.concatenate(
        [jnp.asarray(t[2])[states[:3]], jnp.asarray(t[3])[states[3]][None]]
    )
    numbers = (ranges & 31).astype(jnp.int32)
    starts = ((ranges & 0x7FFFFFFF) >> 5).astype(jnp.int32)
    combo = jnp.array(
        np.array(
            np.meshgrid(np.arange(4), np.arange(4), np.arange(4), [0], indexing="ij")
        )
        .reshape(4, -1)
        .T
    )
    valid = jnp.all(combo < numbers, -1) & (jnp.sum((ranges >> 31) & 1) == 1)
    sp, hp = map(jnp.asarray, t[4:])
    suits = sp[jnp.minimum(starts[:3, None] + combo[:, :3].T, len(sp) - 1)].transpose(1, 0, 2)
    honors = hp[jnp.minimum(starts[3] + combo[:, 3], len(hp) - 1)]
    parts = jnp.concatenate([suits, honors[:, None]], axis=1)
    pair = jnp.max(
        jnp.where(parts[:, :, 0] >= 0, parts[:, :, 0] + jnp.array([0, 9, 18, 27]), -1),
        -1,
    )
    seq = parts[:, 0, 1] | (parts[:, 1, 1] << 7) | (parts[:, 2, 1] << 14)
    # Triplets use a boolean 34-vector, avoiding a global x64 requirement.
    tile_ids = jnp.arange(34)
    trips = ((parts[:, jnp.minimum(tile_ids // 9, 3), 2] >> (tile_ids % 9)) & 1) != 0
    seq_count = parts[:, :, 4].sum(-1)
    anko = parts[:, :, 5].sum(-1)
    peikou = parts[:, :, 6].sum(-1)
    outside = jnp.all(parts[:, :, 7] != 0, -1)
    terminal = jnp.all(parts[:, :, 8] != 0, -1)
    anko_fu = parts[:, :, 9].sum(-1)
    waits = jnp.take(parts[:, jnp.minimum(tile // 9, 3), 10:], tile % 9, axis=-1)
    fixed = meld_counts(melds)
    full = c + fixed.sum(0)
    mk, mb = melds[:, 0], melds[:, 1]
    active = mk >= 0
    closed = jnp.all((mk < 0) | (mk == 3))
    kans = ((mk >= 2) & active).sum()
    fixed_fu = jnp.sum(
        jnp.where(mk == 1, 2, jnp.where(mk == 3, 16, jnp.where(mk >= 2, 8, 0)))
        * jnp.where(jnp.asarray(ORPHANS)[jnp.maximum(mb, 0)], 2, 1)
        * active
    )
    fixed_seq = jnp.sum(jnp.where(mk == 0, 1 << (mb // 9 * 7 + mb % 9), 0))
    seq |= fixed_seq
    trips |= jnp.any((jnp.arange(34) == mb[:, None]) & ((mk > 0) & active)[:, None], 0)
    seq_count += (mk == 0).sum()
    anko += (mk == 3).sum()
    outside &= jnp.all(
        ~active
        | jnp.where(
            mk == 0,
            (mb % 9 == 0) | (mb % 9 == 6),
            jnp.asarray(ORPHANS)[jnp.maximum(mb, 0)],
        )
    )
    terminal &= jnp.all(
        ~active
        | jnp.where(
            mk == 0,
            (mb % 9 == 0) | (mb % 9 == 6),
            (mb < 27) & ((mb % 9 == 0) | (mb % 9 == 8)),
        )
    )
    # Add special patterns as the 65th candidate, with a single placement.
    seven = (jnp.sum(c >= 2) == 7) & ~jnp.any(active) & (c.sum() == 14)
    orphans = (
        jnp.all((c > 0) == jnp.asarray(ORPHANS)) & (c.sum() == 14) & ~jnp.any(active)
    )

    def append(x, value):
        return jnp.concatenate(
            [x, jnp.broadcast_to(jnp.asarray(value, dtype=x.dtype), (1, *x.shape[1:]))],
            0,
        )

    valid = append(valid, seven | orphans)
    pair = append(pair, -1)
    seq = append(seq, 0)
    trips = append(trips, False)
    seq_count = append(seq_count, 0)
    anko = append(anko, 0)
    peikou = append(peikou, 0)
    outside = append(outside, False)
    terminal = append(terminal, False)
    anko_fu = append(anko_fu, 0)
    waits = append(waits, 1)
    special = jnp.arange(65) == 64
    placement = jnp.arange(5)[None, :]
    legal = valid[:, None] & (((waits[:, None] >> placement) & 1) != 0)
    is_tsumo = jnp.arange(2)[None, None, None, :] == 1
    # All candidate/placement/stance/method arrays have shape [65,5,2,2].
    shape = (65, 5, 2, 2)

    def broadcast(x):
        return jnp.broadcast_to(x, shape)

    special_b = special[:, None, None, None]
    opens = (~is_tsumo) & (placement[:, :, None, None] == 1)
    pair_fu = 2 * (
        (pair == seat_wind).astype(jnp.int32) + (pair == round_wind) + (pair >= 31)
    )
    pair_terminal = (pair >= 0) & (pair < 27) & ((pair % 9 == 0) | (pair % 9 == 8))
    pair_outside = pair_terminal | (pair >= 27)
    pinfu = (
        closed
        & (anko[:, None, None, None] == 0)
        & (pair_fu[:, None, None, None] == 0)
        & (placement[:, :, None, None] == 2)
        & ~special_b
    )
    suits = jnp.any(full[:27].reshape(3, 9) > 0, -1).sum()
    honors = jnp.any(full[27:] > 0)
    tanyao = jnp.all((full == 0) | ~jnp.asarray(ORPHANS))
    honroutou = jnp.all((full == 0) | jnp.asarray(ORPHANS))
    green = jnp.zeros(34, bool).at[jnp.array([19, 20, 21, 23, 25, 32])].set(True)
    chuuren_counts = jnp.array([3, 1, 1, 1, 1, 1, 1, 1, 3])
    chuuren = (
        closed
        & (suits == 1)
        & ~honors
        & jnp.any(jnp.all(full[:27].reshape(3, 9) >= chuuren_counts, -1))
        & (full.sum() == 14)
    )
    winds = (full[27:31] >= 3).sum()
    structural_yakuman = (
        orphans.astype(jnp.int32)
        + chuuren
        + jnp.all(full[31:] >= 3)
        + (suits == 0)
        + jnp.all((full == 0) | green)
        + (honroutou & ~honors)
        + (winds == 4)
        + ((winds == 3) & jnp.any(full[27:31] == 2))
        + (kans == 4)
    )
    context_yakuman = is_tsumo & first_draw & (source != 1)
    suuankou = (
        closed
        & (seq_count[:, None, None, None] == 0)
        & (anko[:, None, None, None] == 4)
        & ~opens
        & ~special_b
    )
    yakuman = broadcast(
        structural_yakuman
        + context_yakuman.astype(jnp.int32)
        + suuankou.astype(jnp.int32)
    )
    declared = jnp.array([0, riichi])[None, None, :, None]
    hand_han = (
        tanyao.astype(jnp.int32)
        + 2 * honroutou
        + jnp.where(
            suits == 1,
            jnp.where(honors, jnp.where(closed, 3, 2), jnp.where(closed, 6, 5)),
            0,
        )
        + 2 * (kans == 3)
    )
    context_han = closed * (
        jnp.where(declared == 2, 2, (declared == 1).astype(jnp.int32))
        + ((declared != 0) & ippatsu)
        + is_tsumo
    )
    context_han += (
        (is_tsumo & (source == 1)) + (~is_tsumo & (source == 2)) + (source == 3)
    )
    yakuhai = (
        trips[:, 31:].sum(-1)
        + trips[:, seat_wind].astype(jnp.int32)
        + trips[:, round_wind]
    )
    sanshoku = (seq & (seq >> 7) & (seq >> 14) & 127) != 0
    doukou = jnp.any(trips[:, :9] & trips[:, 9:18] & trips[:, 18:27], -1)
    bits = 0b1001001 << (jnp.arange(3) * 7)
    ittsu = jnp.any((seq[:, None] & bits) == bits, axis=-1)
    chanta = (seq_count > 0) & outside & pair_outside
    junchan = chanta & terminal & pair_terminal
    pattern_han = yakuhai + closed * jnp.where(
        peikou >= 2, 3, (peikou == 1).astype(jnp.int32)
    )
    pattern_han += (
        sanshoku * jnp.where(closed, 2, 1)
        + 2 * doukou
        + ittsu * jnp.where(closed, 2, 1)
    )
    pattern_han += 2 * (seq_count == 0) + 2 * (
        (pair >= 31) & (trips[:, 31:].sum(-1) == 2)
    )
    pattern_han += jnp.where(
        junchan, jnp.where(closed, 3, 2), jnp.where(chanta, jnp.where(closed, 2, 1), 0)
    )
    pattern_han = jnp.where(special, 2 * seven, pattern_han)
    sanankou = ((anko[:, None, None, None] - opens.astype(jnp.int32)) >= 3) & ~special_b
    yaku_han = broadcast(
        hand_han + context_han + pattern_han[:, None, None, None] + pinfu + 2 * sanankou
    )
    raw_fu = (
        20
        + pair_fu[:, None, None, None]
        + anko_fu[:, None, None, None]
        + fixed_fu
        + jnp.where(
            (placement[:, :, None, None] == 0) | (placement[:, :, None, None] >= 3),
            2,
            0,
        )
    )
    raw_fu = (
        raw_fu
        + jnp.where(is_tsumo, 2, jnp.where(closed, 10, 0))
        - jnp.where(opens, jnp.where(jnp.asarray(ORPHANS)[tile], 4, 2), 0)
    )
    fu = jnp.maximum(30, (raw_fu + 9) // 10 * 10)
    fu = jnp.where(pinfu, jnp.where(is_tsumo, 20, 30), fu)
    fu = broadcast(jnp.where(special_b, 25, fu))
    visible_dora = jnp.sum(full * dora) + jnp.sum(owned_red)
    if variant is PRISM_3P:
        visible_dora += nuki * (1 + dora[30])
    han = yaku_han[:, :, :, :, None] + visible_dora + jnp.arange(2)
    if variant is PRISM_3P and ura_dora is not None:
        ura = jnp.sum(full * ura_dora) + nuki * ura_dora[30]
        han += (declared != 0)[..., None] * ura
    yakuman = jnp.broadcast_to(yakuman[:, :, :, :, None], han.shape)
    fu = jnp.broadcast_to(fu[:, :, :, :, None], han.shape)
    han = jnp.where(yakuman > 0, 0, han)
    fu = jnp.where(yakuman > 0, 0, fu)
    base = jnp.where(yakuman > 0, 8000 * yakuman, normal_base(han, fu))
    available = (
        legal[:, :, None, None, None]
        & ((yaku_han > 0) | (yakuman[..., 0] > 0))[:, :, :, :, None]
    )
    base = jnp.where(available, base, 0)
    # Java prefers actual yakuman over kazoe, then base, han, fu; equal final
    # candidates are interchangeable because the public interface has no yaku IDs.
    key = (yakuman > 0).astype(jnp.int32) * 100_000_000 + base * 1024 + han * 128 + fu
    key = jnp.where(available, key, -1).reshape(65 * 5, 2, 2, 2)
    best = jnp.argmax(key, axis=0)

    def choose(x):
        return jnp.take_along_axis(x.reshape(65 * 5, 2, 2, 2), best[None], axis=0)[0]

    selected = jnp.stack([choose(x) for x in (base, han, fu, yakuman)], -1)
    return jnp.where((jnp.max(key, axis=0) >= 0)[..., None], selected, 0).astype(
        jnp.int32
    )
