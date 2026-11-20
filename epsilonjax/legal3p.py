# SPDX-License-Identifier: GPL-3.0-only
"""Independent, host-only TENHOU_3P legality oracle for schema-v2 facts.

Ports Legal, WinLegality, Window and Steps from Epsilon c3b4683d. Only NumPy
and the standard library are used: no supplied legal rows, tokenizer, model,
shape resource or Java runtime participates in the answer. Structural waits
deliberately follow ShapeAnalyzer (concealed copies only); scoring additionally
rejects fifth copies in fixed melds / extracted North, as HandScorer does.
"""
from functools import lru_cache

import numpy as np

PHYSICAL = (0, *range(8, 34))
OUTSIDE = frozenset((0, 8, 9, 17, 18, 26, *range(27, 34)))
GREEN = frozenset((19, 20, 21, 23, 25, 32))


@lru_cache(maxsize=65536)
def _sets(counts):
    """All triplet/run partitions, independently enumerated by lowest tile."""
    tile = next((i for i, count in enumerate(counts) if count), None)
    if tile is None:
        return ((),)
    rest, result = list(counts), []
    if rest[tile] >= 3:
        rest[tile] -= 3
        result.extend(((tile, False), *tail) for tail in _sets(tuple(rest)))
        rest[tile] += 3
    # Manzu has only its terminals; only pin/sou can form sequences.
    if 9 <= tile < 27 and tile % 9 <= 6 and rest[tile+1] and rest[tile+2]:
        for k in range(tile, tile+3):
            rest[k] -= 1
        result.extend(((tile, True), *tail) for tail in _sets(tuple(rest)))
    return tuple(result)


@lru_cache(maxsize=32768)
def _decompositions(counts, melds):
    if sum(counts) != 14-3*melds:
        return ()
    result, rest = [], list(counts)
    for pair, count in enumerate(counts):
        if count >= 2:
            rest[pair] -= 2
            result.extend((pair, sets) for sets in _sets(tuple(rest)) if len(sets) == 4-melds)
            rest[pair] += 2
    return tuple(result)


def _special(counts, melds):
    if melds or sum(counts) != 14:
        return False
    return (sum(c == 2 for c in counts) == 7 or
            (all(counts[t] for t in OUTSIDE) and
             all(not c or t in OUTSIDE for t, c in enumerate(counts))))


@lru_cache(maxsize=32768)
def _waits(counts, melds):
    if sum(counts) != 13-3*melds:
        return frozenset()
    waits, probe = set(), list(counts)
    for tile in PHYSICAL:
        if counts[tile] == 4:
            continue
        probe[tile] += 1
        completed = tuple(probe)
        if _special(completed, melds) or _decompositions(completed, melds):
            waits.add(tile)
        probe[tile] -= 1
    return frozenset(waits)


def _has_yaku(counts, melds, winning, *, tsumo, riichi, ippatsu, source_yaku,
              seat_wind, round_wind, nuki):
    """HandScorer's existence-of-yaku predicate; bonuses never supply a yaku."""
    owned = np.array(counts, dtype=np.int32)
    for kind, base, *_ in melds:
        owned[base] += 3 if kind == 1 else 4
    owned[30] += nuki
    if np.any(owned > 4):
        return False
    size = len(melds)
    special = _special(counts, size)
    decompositions = _decompositions(counts, size)
    if not special and not decompositions:
        return False
    # Kokushi and seven pairs always carry a yaku. Closed tsumo / riichi and
    # source yaku still require a completed, physically possible hand above.
    closed = all(m[0] == 3 for m in melds)
    if special or (closed and (tsumo or riichi)) or ippatsu or source_yaku:
        return True
    kinds = {t for t, c in enumerate(counts) if c} | {int(m[1]) for m in melds}
    suits = {t//9 for t in kinds if t < 27}
    kans = sum(m[0] in (2, 3, 4) for m in melds)
    if (not kinds & OUTSIDE or kinds <= OUTSIDE or kinds <= GREEN or
            all(t >= 27 for t in kinds) or len(suits) == 1 or kans >= 3):
        return True  # tanyao, honroutou, green/honor/terminal yakuman, flush, kans
    fixed_triplets = {int(m[1]) for m in melds}
    ankans = sum(m[0] == 3 for m in melds)
    value_tiles = {31, 32, 33, seat_wind, round_wind}
    for pair, sets in decompositions:
        concealed_triplets = {t for t, run in sets if not run}
        triplets = concealed_triplets | fixed_triplets
        runs = [t for t, run in sets if run]
        run_set = set(runs)
        if (triplets & value_tiles or not runs or
                any({s*9, s*9+3, s*9+6} <= run_set for s in range(3)) or
                any({t, t+9, t+18} <= triplets for t in range(9)) or
                any({t, t+9, t+18} <= run_set for t in range(7)) or
                (pair in (31, 32, 33) and len(triplets & {31, 32, 33}) == 2) or
                (pair in OUTSIDE and triplets <= OUTSIDE and
                 all(t % 9 in (0, 6) for t in runs)) or
                (closed and len(runs) != len(run_set)) or
                {27, 28, 29, 30} <= (triplets | {pair})):
            return True
        # A winning tile can belong to several groups. Ron opens a triplet
        # only in the shanpon assignment; pair/run assignments keep it closed.
        assignments = []
        if winning == pair:
            assignments.append(('pair', pair))
        assignments.extend(('run' if run else 'triplet', t) for t, run in sets
                           if (t <= winning <= t+2 if run else t == winning))
        for wait, base in assignments:
            concealed = len(concealed_triplets)+ankans-int(not tsumo and wait == 'triplet')
            ryanmen = (wait == 'run' and winning != base+1 and
                       not (base % 9 == 0 and winning == base+2) and
                       not (base % 9 == 6 and winning == base))
            if concealed >= 3 or (closed and len(runs) == 4 and pair not in value_tiles and ryanmen):
                return True
    return False


def legal_actions(facts):
    """Return int32[n,4] kind/tile/selection/chi_base rows in Java order.

    ``facts`` is schema v2 with ``legal`` and ``legal_count`` removed. No pass
    is emitted for a response with no alternatives (Java opens no decision).
    Inputs are never mutated. This is a qualification oracle, not a JIT API.
    """
    if int(facts['schema_version']) != 2:
        raise ValueError('legal3p requires schema_version=2')
    hand = np.asarray(facts['hand'])
    r = np.asarray(facts['round'])
    all_melds = np.asarray(facts['melds'])
    if hand.shape != (34,) or r.shape != (15,) or all_melds.shape != (3, 4, 5):
        raise ValueError('legal3p requires schema-v2 hand/round/meld shapes')
    if np.any((hand < 0) | (hand > 4)) or np.any(hand[1:8]):
        raise ValueError('illegal TENHOU_3P concealed tiles')
    kind, dealer, kyoku, wall = map(int, r[[0, 2, 3, 6]])
    drawn, drawn_red = int(r[10]), bool(r[11])
    if not 0 <= kind <= 4:
        raise ValueError('unknown decision kind')
    events = np.asarray(facts['events'])
    events = events[(int(facts['event_head'])+np.arange(int(facts['event_count']))) % len(events)]
    melds = all_melds[0, all_melds[0, :, 0] >= 0]
    count_melds = len(melds)
    counts = tuple(map(int, hand))
    riichi = bool(facts['riichi'][0])
    reds = np.asarray(facts['hand_red'], dtype=bool)
    nuki = int(np.sum((events[:, 0] == 7) & (events[:, 1] == 0)))
    kans_per_seat = np.sum(np.isin(all_melds[:, :, 0], (2, 3, 4)), axis=1)
    kans = int(kans_per_seat.sum())
    actions = []

    def add(action_kind, tile=-1, selection=0):
        actions.append((action_kind, tile, selection, -1))

    def discards(action_kind, tile, drawn_tile=-1):
        from_draw = tile == drawn_tile
        red = tile in (13, 22) and bool(reds[tile//9])
        plain = hand[tile]-int(red)-int(from_draw and not drawn_red)
        if red and not (from_draw and drawn_red):
            add(action_kind, tile, 2)
        if plain > 0:
            add(action_kind, tile, 1)
        if from_draw:
            add(action_kind, tile, 4 if drawn_red else 3)

    def win(completed, tsumo):
        source_yaku = ((bool(r[12]) or wall == 0) if tsumo else
                       (kind == 2 or (kind == 1 and wall == 0)))
        return _has_yaku(completed, melds, drawn, tsumo=tsumo, riichi=riichi,
            ippatsu=bool(facts['ippatsu'][0]), source_yaku=source_yaku,
            seat_wind=27+(-dealer) % 3, round_wind=27+kyoku//3, nuki=nuki)

    if kind == 0:
        if win(counts, True):
            add(7)
        if riichi:
            if wall > 0 and kans < 4 and hand[drawn] == 4:
                before, after = list(counts), list(counts)
                before[drawn] -= 1
                after[drawn] -= 4
                if _waits(tuple(before), count_melds) == _waits(tuple(after), count_melds+1):
                    add(4, drawn)
            if wall > 0 and drawn == 30:
                add(11)
            add(0, drawn, 4 if drawn_red else 3)
        else:
            if wall > 0 and kans < 4:
                for tile in np.flatnonzero(hand == 4):
                    add(4, int(tile))
                for meld in melds:
                    if meld[0] == 1 and hand[meld[1]]:
                        add(5, int(meld[1]))
            if wall > 0 and hand[30]:
                add(11)
            if facts['scores'][0] >= 1000 and wall >= 3 and all(m[0] == 3 for m in melds):
                for tile in np.flatnonzero(hand):
                    probe = list(counts)
                    probe[tile] -= 1
                    if _waits(tuple(probe), count_melds):
                        discards(6, int(tile), drawn)
            for tile in np.flatnonzero(hand):
                discards(0, int(tile), drawn)
            interrupted = np.any(np.isin(events[:, 0], (1, 2, 3, 4, 5, 7)))
            own_discard = np.any((events[:, 0] == 0) & (events[:, 1] == 0))
            if not interrupted and not own_discard and sum(hand[t] > 0 for t in OUTSIDE) >= 9:
                add(10)
    elif kind == 3:
        if not len(melds) or melds[-1, 0] != 1:
            raise ValueError('post-call discard requires the last meld to be pon')
        for tile in np.flatnonzero(hand):
            if tile != melds[-1, 2]:
                discards(0, int(tile))
    else:
        # WinLegality.claimable uses all structural waits for river furiten,
        # even waits without a yaku. Called-away discards remain in the river.
        waits = _waits(counts, count_melds)
        river = set(map(int, events[(events[:, 0] == 0) & (events[:, 1] == 0), 2]))
        if (drawn in waits and not bool(r[7]) and not waits & river and
                r[9] != 0 and (kind != 2 or r[13] == 1)):
            completed = list(counts)
            completed[drawn] += 1
            if win(tuple(completed), False):
                add(8)
        # Steps disables calls when the next discard would abort on four kans
        # split across seats. TENHOU_3P permits calling North, and forbids chi.
        abort = kans == 4 and np.max(kans_per_seat) < 4
        if kind == 1 and wall > 0 and not riichi and not abort and r[9] != 0:
            red = drawn in (13, 22) and bool(reds[drawn//9])
            if red and hand[drawn] >= 2:
                add(2, drawn, 2)
            if hand[drawn]-int(red) >= 2:
                add(2, drawn, 1)
            if hand[drawn] == 3 and kans < 4:
                add(3, drawn)
        if actions:
            add(9)
    return np.asarray(actions, dtype=np.int32).reshape(-1, 4)
