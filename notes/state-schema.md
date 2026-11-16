# Engine-neutral decision state, version 1

This is the standalone GPL-3.0 EpsilonJAX boundary. Runtime dependencies are
JAX, NumPy, the shipped hand-shape table, and externally loaded model weights.
There are no evaluator imports, private sources, Java processes, callbacks,
or precomputed model features in this boundary.

`epsilonjax.state.empty_state()` allocates one decision. Every leaf is a fixed
shape array. Stack identical capacities for batches. Seats are relative to the
observer: self 0, next seat 1, opposite 2, preceding seat 3. Absolute seat numbers
are used only to break score ties. Tile types are physical m1..m9 = 0..8,
p1..p9 = 9..17, s1..s9 = 18..26, east/south/west/north/white/green/red = 27..33.
Red fives retain their ordinary tile type and have separate boolean flags.
All integers are int32; booleans are bool. Negative optional IDs mean absent.

| Key | Shape | Contents |
| --- | --- | --- |
| `round` | `[15]` | decision kind, absolute observer, relative dealer, zero-based kyoku, honba, kyotaku, live wall remaining, temporary/persistent-riichi furiten, last-event kind, last-event relative seat, last-event tile, last-event red, rinshan, last-kan kind, deferred-dora |
| `scores` | `[4]` | Current scores in points, after accepted riichi deposits |
| `hand` | `[34]` | Concealed counts including the current drawn tile; excludes melds |
| `hand_red` | `[3]` | Concealed red five present, in physical m/p/s order |
| `riichi` | `[4]` | 0 none, 1 riichi, 2 double riichi |
| `ippatsu` | `[4]` | Ippatsu still applies |
| `initial_indicator` | `[2]` | Initial dora indicator tile and red flag |
| `events` | `[E,10]`, default E=128 | Current round's entire public history, including kan-dora reveals |
| `event_head` | `[]` | Physical index of oldest event in the ring |
| `event_count` | `[]` | Number of valid events, never cumulative count of overwritten entries |
| `melds` | `[4,4,5]` | Current melds per relative seat in formation order; kakan replaces its pon |
| `legal` | `[A,5]`, default A=32 | Contiguous legal prefix in engine order; no sorting or deduplication |
| `legal_count` | `[]` | Number of valid legal actions, at least one |

Round enums: decision kind TURN=0, RESPONSE=1, CHANKAN=2, POST_CALL_DAHAI=3.
Kyoku 0..3 is East, 4..7 South, 8..11 West. Last-event kind NONE=0, DRAW=1,
DISCARD=2, KAN_ATTEMPT=3. Last-kan kind ANKAN=0, KAKAN=1, absent=-1.
After chi/pon, last event is NONE with seat/tile/kan kind -1 and false flags.
The drawn tile is derived from a last DRAW belonging to relative seat 0.

Each event has columns `kind, author, tile, red, tsumogiri, riichi_declaration,
called_by, called_tile, source, aka_source`. Kinds are DISCARD=0, CHI=1, PON=2,
DAIMINKAN=3, ANKAN=4, KAKAN=5, DORA_INDICATOR=6. A discard retains `called_by`
when called; otherwise it is -1. A call immediately follows its source discard
in raw public history, possibly with a dora reveal between them. Meld `tile` is
its minimum tile. Meld `source` here is the source's observer-relative seat,
not the offset relative to the meld's author. For ankan source/called tile are
-1. Meld `aka_source`: 0 none, 1 called tile, 2 consumed hand, 3 added kan tile.
Meld red/tsumogiri/riichi flags are zero. For dora events author and all optional
IDs are -1; tile and red identify the indicator. Initial dora has no event token.
The Java public dora API exposes only a per-suit visible-red mask. Its exporter
repeats that suit flag on the corresponding indicators; it cannot recover the
individual red indicator when that suit appears more than once. Engines with
physical indicator identities may supply the true red flags instead. Only the
aggregate visible-red mask is consumed, so both encodings give identical features.
Kan indicators occur after the ankan event, or after the next event authored by
the corresponding open-kan author, as in Java's `Observation.kanDoraEvent`.

Each current meld has columns `kind, base_tile, called_tile, source_offset,
aka_source`. Kind CHI=0, PON=1, DAIMINKAN=2, ANKAN=3, KAKAN=4; absent slots
have kind=-1. Here source_offset is relative to that meld's owner (1,2,3; -1 for
ankan). The current meld array must agree with the public event log.

Each legal action has columns `kind, main_tile, tile_selection, chi_base,
engine_id`. Kind DAHAI=0, CHI=1, PON=2, DAIMINKAN=3, ANKAN=4, KAKAN=5,
RIICHI_DAHAI=6, TSUMO_AGARI=7, RON_AGARI=8, PASS=9, KYUSHU_KYUHAI=10.
`main_tile` is the called tile for chi, its tile for other tile actions, -1 for
win/pass/kyushu. `chi_base` is the sequence's minimum tile, -1 otherwise.
Selections: NOT_APPLICABLE=0, NON_AKA=1, AKA=2, TSUMOGIRI=3,
TSUMOGIRI_AKA=4. Opaque `engine_id` is returned by `actions.engine_action` and
does not enter model features. Padding kind is -1; other padding values do not
affect computation. Engine adapters must retain legal action order to preserve
Java's last tie-break. The provided Java exporter reads that order directly
from the jar's engine. Post-call discards are generated inside EpsilonJAX in
Java order, with exact kuikae and red-tile selection.

The ring may wrap its physical storage, but must retain the entire current
round. Reset it at round start. The upstream maximum is 110 public tokens, so
128 slots suffice without dropping history. Smaller E buckets may be used only
when the history fits. Shape or capacity errors are rejected by host validation;
JIT callers are responsible for valid arrays and sufficient transition capacity.

```python
import jax
from epsilonjax.state import validate
from epsilonjax.tokenizer import tokenize
from epsilonjax.model import forward_one
from epsilonjax.actions import engine_action

state = validate(engine_adapter_state)
encode = jax.jit(tokenize, static_argnames=('transitions',))
row = encode(state, transitions=192)
output = jax.jit(forward_one)(params, row)
engine_id = engine_action(state, output.chosen)
# For batching: jax.jit(jax.vmap(lambda s: tokenize(s, transitions=192))).
```

Output is the phase-1 dense network row: fixed ROUND/SEAT/TILE tokens followed
by E event slots, padded transitions and padded actions. `ROW_COLUMN` packed
offsets are zero, and action references are local. Masks define valid prefixes.
Categories use Java enum/ID + 1 and raw counts; absent values are zero. Scalar
fields are rounded to bf16 and widened to fp32 exactly at the writer boundary.
The two exact feature arrays remain fp32. Relation codes for masked padding are
unspecified and are ignored by attention.

All feature calculation, decomposition/yaku/fu scoring, wait projection,
relations, transition layout and network selection run on device. Host work is
restricted to input validation/stacking, one-time table and weight loading, and
fixture/report I/O. There is no NumPy scoring fallback. Scoring covers 34 waits
by dama/declared riichi, ron/tsumo and plain/red. Dead waits are retained in shape
features; projections weight only unseen copies. Scoring uses visible dora only.
