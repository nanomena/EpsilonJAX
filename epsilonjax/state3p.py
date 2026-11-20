# SPDX-License-Identifier: GPL-3.0-only
"""State boundary v2 for TENHOU_3P; see notes/state-schema-3p.md.

Physical tile and upstream action/meld ordinals stay stable at the boundary.
Only the network vocabulary is compacted. Full history includes North once.
"""
import jax
import jax.numpy as jnp
import numpy as np

from . import state as st
from .scoring import meld_counts
from .shape3p import PHYSICAL

VERSION = 2


def empty_state(*, events=128, actions=32):
    s = st.empty_state(events=events, actions=actions)
    s.update(schema_version=np.int32(VERSION), scores=np.full(3, 35000, np.int32),
             riichi=np.zeros(3, np.int32), ippatsu=np.zeros(3, bool),
             melds=np.full((3, 4, 5), -1, np.int32),
             flags=np.zeros(2, bool))  # engine firstCycle, callMade
    return s


def validate(state):
    s = {k: np.asarray(v) for k, v in state.items()}
    if 'events' not in s or 'legal' not in s or s['events'].ndim != 2 or s['legal'].ndim != 2:
        raise ValueError('3P state requires events and legal tables')
    expected = empty_state(events=len(s['events']), actions=len(s['legal']))
    if set(s) != set(expected) or any(s[k].shape != v.shape for k, v in expected.items()):
        raise ValueError('state keys/shapes differ from schema v2 (3P)')
    if int(s['schema_version']) != VERSION:
        raise ValueError('unsupported 3P state version')
    for k, v in expected.items():
        if s[k].dtype.kind not in ('i', 'u', 'b'):
            raise ValueError(f'{k}: integer or boolean boundary required')
        if v.dtype == bool and np.any((s[k] != 0) & (s[k] != 1)):
            raise ValueError(f'{k}: invalid boolean')
        if np.any(s[k] < -2147483648) or np.any(s[k] > 2147483647):
            raise ValueError(f'{k}: int32 range exceeded')
        s[k] = s[k].astype(v.dtype)
    n, e, head = map(int, (s['legal_count'], s['event_count'], s['event_head']))
    if not 1 <= n <= len(s['legal']) or not 0 <= e <= min(len(s['events']), 91) or not 0 <= head < len(s['events']):
        raise ValueError('3P capacity exceeded or no legal action')
    c, r, a = s['hand'], s['round'], s['legal'][:n]
    present = np.zeros(34, bool)
    present[list(PHYSICAL)] = True
    if np.any((c < 0) | (c > 4)) or np.any(c[~present]) or s['hand_red'][0]:
        raise ValueError('3P hand contains absent/invalid tiles or red man')
    if np.any(s['hand_red'] & (c[[4, 13, 22]] == 0)):
        raise ValueError('red tile missing from hand')
    if not 0 <= r[st.KIND] <= 4 or not 0 <= r[st.OBSERVER] < 3 or not 0 <= r[st.DEALER] < 3 or not 0 <= r[st.KYOKU] <= 8:
        raise ValueError('invalid 3P round')
    if np.any((a[:, 0] < 0) | (a[:, 0] > 11) | (a[:, 0] == 1)) or np.any(s['legal'][n:] != -1):
        raise ValueError('invalid 3P legal action or padding')
    if np.any((a[:, 1] < -1) | (a[:, 1] >= 34)) or np.any((a[:, 2] < 0) | (a[:, 2] > 4)) or np.any(a[:, 3] != -1) or np.any(a[:, 4] < 0):
        raise ValueError('invalid legal action fields')
    if np.any(~present[a[a[:, 1] >= 0, 1]]) or np.any(a[a[:, 0] == 11, 1:3] != [-1, 0]):
        raise ValueError('invalid action tile or nuki selection')
    if not -1 <= r[st.LAST_TILE] < 34 or (r[st.LAST_TILE] >= 0 and not present[r[st.LAST_TILE]]):
        raise ValueError('invalid last-event tile')
    if not 0 <= r[st.LAST] <= 4 or not -1 <= r[st.LAST_SEAT] < 3 or not -1 <= r[st.KAN_KIND] <= 2:
        raise ValueError('invalid last-event metadata')
    initial = s['initial_indicator']
    if not 0 <= initial[0] < 34 or not present[initial[0]] or initial[1] not in (0, 1):
        raise ValueError('invalid initial indicator')
    if np.any((s['riichi'] < 0) | (s['riichi'] > 2)):
        raise ValueError('invalid riichi state')
    m = s['melds']
    for seat in range(3):
        count = int(np.sum(m[seat, :, 0] >= 0))
        active_melds = m[seat, :count]
        if np.any(m[seat, count:] != -1) or np.any((active_melds[:, 0] < 1) | (active_melds[:, 0] > 4)):
            raise ValueError('invalid 3P meld kind or prefix')
        if np.any((active_melds[:, 1] < 0) | (active_melds[:, 1] >= 34)) or np.any(~present[active_melds[:, 1]]):
            raise ValueError('invalid meld tile')
        if np.any((active_melds[:, 3] < -1) | (active_melds[:, 3] > 2)) or np.any((active_melds[:, 4] < 0) | (active_melds[:, 4] > 3)):
            raise ValueError('invalid meld source/red metadata')
    ev = s['events'][(head+np.arange(len(s['events']))) % len(s['events'])]
    active = ev[:e]
    if np.any((active[:, 0] < 0) | (active[:, 0] > 7) | (active[:, 0] == 1)):
        raise ValueError('invalid 3P public event')
    if np.any((active[:, 2] < 0) | (active[:, 2] >= 34)) or np.any(~present[active[:, 2]]):
        raise ValueError('absent public tile')
    if np.any(active[active[:, 0] == 7, 2] != 30) or np.sum(active[:, 0] == 7) > 4:
        raise ValueError('invalid North extractions')
    if np.any((active[active[:, 0] != 6, 1] < 0) | (active[active[:, 0] != 6, 1] > 2)):
        raise ValueError('invalid event author')
    if np.any(active[active[:, 0] == 6, 1] != -1):
        raise ValueError('indicator must have no author')
    if np.any(ev[e:] != -1):
        raise ValueError('event padding must be -1')
    return s


def dora_from(tile):
    return jnp.where(tile == 0, 8, jnp.where(tile == 8, 0, st.dora_from(tile)))


@jax.named_call
def history(s):
    # Shared ring/link/safety algorithm; three-seat facts are rebuilt below.
    ev = s['events'][(s['event_head']+jnp.arange(len(s['events']))) % len(s['events'])]
    pos = jnp.arange(len(ev))
    valid = pos < s['event_count']
    kind, author, tile, red, _, riichi, called, called_tile, source, aka = ev.T
    discard = valid & (kind == 0)
    meld = valid & (kind >= 1) & (kind <= 5)
    indicator = valid & (kind == 6)
    nuki = valid & (kind == 7)
    one = jnp.arange(34)[None, :] == tile[:, None]
    own = author[:, None] == jnp.arange(3)
    discards = jnp.sum(discard[:, None] & own, 0)
    last = jnp.max(jnp.where(discard[:, None] & own, pos[:, None], -1), 0)
    declaration = jnp.min(jnp.where((discard & (riichi != 0))[:, None] & own, pos[:, None], 999), 0)
    declaration = jnp.where(declaration == 999, -1, declaration)
    index = jnp.sum((pos[None, :] <= pos[:, None]) & (author[None, :] == author[:, None]) & discard[None, :], -1)-1
    river = jnp.any((discard[:, None] & own)[:, :, None] & one[:, None, :], 0)
    after = jnp.any((discard[:, None] & ~own & (declaration[None, :] >= 0) & (pos[:, None] > declaration[None, :]))[:, :, None] & one[:, None, :], 0)
    cycle = jnp.any((discard[:, None] & ~own & (pos[:, None] > last[None, :]))[:, :, None] & one[:, None, :], 0)
    safety = jnp.where(river, 1, jnp.where(after, 2, jnp.where(cycle, 3, 0)))
    pon = jnp.max(jnp.where((pos[None, :] < pos[:, None]) & (kind[None, :] == 2) & (author[None, :] == author[:, None]) & (tile[None, :] == tile[:, None]) & valid[None, :], pos[None, :], -1), -1)
    previous = jnp.max(jnp.where((pos[None, :] < pos[:, None]) & valid[None, :] & (kind[None, :] != 6), pos[None, :], -1), -1)
    kan = meld & (kind >= 3)
    kans = jnp.nonzero(kan, size=4, fill_value=0)[0]
    link = jnp.where(kind == 5, pon, jnp.where((kind >= 1) & (kind <= 3), previous, -1))
    link = jnp.where(indicator, kans[jnp.clip(jnp.cumsum(indicator)-1, 0, 3)], link)
    m = jnp.stack([kind-1, tile, called_tile, source, aka], -1)
    mc = jnp.where((kind == 5)[:, None], one, meld_counts(m))*meld[:, None]
    visible = jnp.sum(one*((discard & (called < 0)) | indicator | nuki)[:, None]+mc, 0)
    initial = s['initial_indicator'][0]
    visible += jnp.arange(34) == initial
    dora = jnp.sum((jnp.arange(34)[None, :] == dora_from(tile)[:, None])*indicator[:, None], 0)
    dora += jnp.arange(34) == dora_from(initial)
    present = jnp.zeros(34, bool).at[jnp.array(PHYSICAL)].set(True)
    unseen = 4*present-visible-s['hand']
    fives = jnp.array([4, 13, 22])
    seen_red = s['hand_red'] | jnp.any(((discard | indicator) & (red != 0))[:, None] & (tile[:, None] == fives), 0)
    seen_red |= jnp.any(meld[:, None] & (aka != 0)[:, None] & (tile[:, None]//9 == jnp.arange(3)), 0)
    seen_red |= (initial == fives) & (s['initial_indicator'][1] != 0)
    unseen_red = jnp.zeros(34, bool).at[fives].set(~seen_red & jnp.array([False, True, True]))
    h = s['hand'][:27].reshape(3, 9)
    first_meld = jnp.min(jnp.where(meld[:, None] & (tile[:, None]//9 == jnp.arange(3)), pos[:, None], 999), 0)
    first_event = jnp.min(jnp.where((discard | meld)[:, None] & (tile[:, None]//9 == jnp.arange(3)), pos[:, None], 999), 0)
    indicators = jnp.concatenate([s['initial_indicator'][None, :], jnp.stack([tile, red], -1)])
    iv = jnp.concatenate([jnp.array([True]), indicator])
    ip = jnp.cumsum(iv)-1
    key = jnp.sum(jnp.where(iv[:, None] & (indicators[:, 0, None]//9 == jnp.arange(3)), (16+indicators[:, 0, None] % 9) << (5*(4-ip[:, None])+1), 0), 0)
    key |= jnp.any(iv[:, None] & (indicators[:, 1, None] != 0) & (indicators[:, 0, None]//9 == jnp.arange(3)), 0).astype(jnp.int32)
    columns = [-h.sum(-1), *[-h[:, i] for i in range(9)], -s['hand_red'].astype(jnp.int32), first_meld, -key, first_event, jnp.arange(3)]
    order = jnp.lexsort(jnp.stack(columns[::-1])[:, 1:])+1
    canonical = jnp.zeros(3, jnp.int32).at[order].set(jnp.array([1, 2]))
    physical_map = jnp.concatenate([(canonical[:, None]*9+jnp.arange(9)).reshape(-1), jnp.arange(27, 34)])
    compact = jnp.full(34, -1, jnp.int32).at[jnp.array(PHYSICAL)].set(jnp.arange(27))
    return dict(events=ev, valid=valid, discard=discard, meld=meld, indicator=indicator,
        nuki=jnp.sum(nuki[:, None] & own, 0), discards=discards, last_discard=last,
        declaration=declaration, discard_index=index, river=river, safety=safety,
        link=link, visible=visible, dora=dora, unseen=unseen, unseen_red=unseen_red,
        canonical=canonical, tile_map=compact[physical_map],
        physical=jnp.argsort(physical_map)[jnp.array(PHYSICAL)], kans=jnp.sum(kan),
        first_cycle=s['flags'][0], call_made=s['flags'][1])


canonical_tile = st.canonical_tile
