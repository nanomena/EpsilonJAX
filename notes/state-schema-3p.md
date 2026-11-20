# Three-player boundary v2

Explicit `variant=PRISM_3P` selects this contract. Default APIs retain v760/v1.
The source authority is Epsilon `c3b4683dcc6c3dee29177c9f6e57f536078446d8`,
`TENHOU_3P`, release `epsilon-prism-3p-u3-v413`. `schema_version=2` is a
scalar int32 in every row; a v1 state is never upgraded by guessing its shape.

All arrays are int32 except the boolean arrays below. Physical tile kinds are
0..33; 2m..8m have zero counts and never occur in events/actions. Compact neural
tile indices are `(0,8,9,...,33)` mapped to 0..26 after pin/sou canonicalization.
Manzu stays fixed. Scores are points, not 100-point units. Seats and meld sources
are relative to the observer modulo 3; the observer itself is an absolute seat.
Initial-seat ties use `(observer + relative_seat) % 3`.

| Key | Shape | Meaning |
| --- | --- | --- |
| `schema_version` | scalar | Exactly 2 |
| `round` | `[15]` | KIND, OBSERVER, DEALER, KYOKU, HONBA, KYOTAKU, WALL, TEMPORARY, LAST, LAST_SEAT, LAST_TILE, LAST_RED, RINSHAN, KAN_KIND, DEFERRED; the indices in `state.py` |
| `flags` | `[2]` bool | Engine `firstCycle`, `callMade`. Preserve engine timing during open claim windows. Nuki is not a meld/call. |
| `scores`, `riichi`, `ippatsu` | `[3]` | Relative seats; riichi 0/1/2 = none/riichi/double; ippatsu boolean |
| `hand` | `[34]` | Observer's concealed counts, including drawn tile |
| `hand_red` | `[3]` bool | Concealed red five in man/pin/sou; man always false |
| `initial_indicator` | `[2]` | Physical kind, red flag; no event token for this indicator |
| `events` | `[capacity,10]` | Full ring, including extra dora indicators; padding all -1 |
| `event_head`, `event_count` | scalar | Oldest event's ring index, number valid; no history truncation |
| `melds` | `[3,4,5]` | kind/base/called/source/aka; absent all -1. Source is relative to observer, not Java enum ordinal. |
| `legal` | `[capacity,5]` | kind/tile/selection/chi_base/opaque engine ID; absent all -1. Chi base always -1 in this variant. |
| `legal_count` | scalar | Valid contiguous prefix, 1..capacity |

Exporter capacities are 128 history slots and 32 legal actions. At most 91
history entries can be valid (87 engine events + 4 indicator tokens); 128 is
the ring storage capacity, while the released network's event capacity is 96.
The tokenizer can use a larger masked bucket. Use **352 transitions** unless a
smaller bucket has been checked with `actions.layout(..., variant=PRISM_3P)`.
The dense row's `ROW_COLUMN[5]` reports the required count even on overflow.

`KIND`: TURN=0, RESPONSE=1, CHANKAN=2, POST_CALL_DAHAI=3, NUKI_RESPONSE=4.
`LAST`: none=0, draw=1, discard=2, kan attempt=3, nuki=4. `KAN_KIND`:
none=-1, ankan=0, kakan=1, daiminkan=2. KYOKU is 0..8 (East 1..West 3).

Event columns are kind/author/tile/red/tsumogiri/riichi/called_by/called_tile/
source/aka_source. Event kinds keep the old physical meld ordinals: discard=0,
chi=1 (forbidden), pon=2, daiminkan=3, ankan=4, kakan=5, indicator=6,
**nuki=7**. Indicators have author=-1. A nuki row has tile=30, three false flags,
and all four trailing columns -1. Each extracted North occurs once, including
when it opens a ron window. The history derives seat nuki counts from these
events. A called river tile is counted in its meld only; kakan adds one public
tile; nuki adds one public North outside the river and melds.

Meld kinds: chi=0 (forbidden), pon=1, daiminkan=2, ankan=3, kakan=4.
Aka source: none=0, called=1, consumed=2, added=3. Ankan has source/called=-1.
Kakan replaces its original pon slot; it does not append a fifth meld.

Action kinds are upstream **unfiltered** ordinals: discard=0, chi=1 (forbidden),
pon=2, daiminkan=3, ankan=4, kakan=5, riichi discard=6, tsumo=7, ron=8, pass=9,
kyushu=10, nuki=11. Tile selection is 0 none, 1 plain, 2 red, 3 tsumogiri plain,
4 tsumogiri red. Nuki's boundary tile is -1/selection 0; the tokenizer writes
North as MAIN_TILE. The neural action vocabulary excludes CHI, independently of
this boundary. Opaque Java IDs are never the host sanma IDs; stage 3 still needs
its explicit adapter (including native riichi offset 88).

History links, safety and canonicalization use full public positions, including
interleaved dora tokens. First-cycle flags come from the engine; double-riichi
and first-draw win projections additionally account for all nuki declarations.
The tokenizer reserves one replacement draw at both CHANKAN and NUKI_RESPONSE.
Extracted North counts toward own four-copy ownership when filtering waits,
and earns `1 + indicator multiplicity` per copy. Held North receives indicator
bonuses only. Optional supplied ura weights count held/fixed/extracted North
only in the declared scoring stance. Observation features deliberately use
visible indicators, with ura eligibility and indicator count as separate fields.

`actions.played_index(..., variant=PRISM_3P)` applies TSUMOGIRI twin conversion
after raw greedy selection. `policy.decide(..., variant=PRISM_3P)` returns the
raw legal index as `chosen`, and the converted opaque ID as `engine_action`.
It reports transition count/capacity for caller-side overflow checks.
