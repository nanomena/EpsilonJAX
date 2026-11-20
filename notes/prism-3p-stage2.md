# Epsilon-Prism 3P stage 2: implementation and node review

Source: **c3b4683dcc6c3dee29177c9f6e57f536078446d8**, release
`epsilon-prism-3p-u3-v413`. This change implements the state-to-input path.
**Numerical acceptance is pending the reviewer node run.** No Java/JAR/javac,
JAX program, pytest, SSH, push, PR or commit was run on the desktop. The existing
stage 1 receipt and fixture bytes are preserved. No generated stage 2 receipt or
engine fixture is claimed here. The new packaged shape resource is upstream
data, not generated fixture data. Nothing under `build/` or `.cache/` is added.

Desktop source checks passed: `python3 -m compileall -q epsilonjax tools tests`
and `git diff --check`. The existing fixtures, `hand-shape-v4.bin`, v760
`features.py`/`shape.py`, and `notes/prism-3p-parity.json` have no diff.

Reviewer first node run, commit `d1ca82a`: Java compilation succeeded with
seven upstream warnings. Corpus construction stopped on seat 1's refused ron
in the pao script (old line 117), before export. The follow-up below is source
reviewed and syntax checked only; it still requires the next node run.

Subsequent external node receipt, now stored by external commit `a458e74`:
all **40 scenes / 63 distinct decisions / 21 endings** exported successfully.
All 63 tensor comparisons, 63 wait-probe checks (1,294 score samples), 41
transport checks and 21 ending checks passed. FP32 packed/state forwards and
raw/played decisions passed on all 63 rows; maximum FP32 score error was
`7.152557373046875e-7`, maximum exact-feature relative error
`1.1175869063518052e-7`. BF16 maximum score error was `0.0036374330520629883`,
but raw/played decisions disagreed on `eight-replacements/kan-2` (Java gap
`8.556991815567017e-6`) and `progression/round-8/case-2/winner-0` (gap
`1.690443605184555e-5`). Both packed-input and state-derived BF16 checks expose
the same disagreements. The strict overall report remains **failed**, with
`accepted=false`; the scenes and acceptance criteria are retained. These are
results read from the external receipt, not Java/JAX runs on this desktop.

## Independent legality and BF16 rounding follow-up

`epsilonjax.legal3p.legal_actions(facts)` now derives `int32[n,4]` alternatives
from schema-v2 facts with `legal` and `legal_count` removed. It independently
enumerates structural decompositions/waits and checks yaku, furiten, riichi,
kans, North extractions, post-pon swap bans, red selections and Java ordering.
It uses NumPy and the standard library, without Java, JAX, supplied legal rows
or the tokenizer's shape/scoring implementation. Engine structural waits remain
distinct from physical ownership checks at win time, including extracted North.

Desktop NumPy qualification against the stored corpus passed **all 63 distinct
decisions in 40 scenes**, including exact action ordering and the duplicate
single-row export. This is a legality result; the existing full node receipt
`notes/prism-3p-state-parity.json` is retained unchanged. Syntax compilation and
`git diff --check` also passed. No Java, JAX program or pytest was run locally.

The state checker includes legality in each decision's checks. Its new
`--legal-only` mode reads the stored fixtures with NumPy and needs no weights
or JAX. Full qualification accepts a BF16 action disagreement only when the
**two disputed actions' Java FP32 scores** differ by strictly less than the
stage 1 threshold **2e-3**. Both raw and played actions, physical action rows,
FP32 gap, threshold and rounding disposition are recorded under `near_ties`,
with the packed/state source. FP32 action differences still fail, as do BF16
differences at or above the threshold. Score tolerances, finite/padding checks
and tsumogiri conversion checks remain required.

The old receipt's quoted `8.556991815567017e-6` and `1.690443605184555e-5`
were BF16 margins. Reading the stored FP32 scores for the actual disputed
actions instead gives **0.00013020075857639313** for
`eight-replacements/kan-2` (row 5), and **0.00001619313843548298** for
`progression/round-8/case-2/winner-0` (row 0). Both qualify as rounding under
the unchanged threshold. A new full node run is still required for a new
numerical acceptance receipt.

Using existing fixtures/weights on the node (no re-export required):

```sh
cd EpsilonJAX
.venv/bin/python tools/check_state_parity_3p.py \
  --fixtures tests/fixtures/prism3p-state --legal-only \
  --report /tmp/prism-3p-legal-parity.json
.venv/bin/python tools/check_state_parity_3p.py \
  --fixtures tests/fixtures/prism3p-state --platform cpu \
  --report /tmp/prism-3p-state-parity-updated.json
EPSILONJAX_3P_STATE_FIXTURES="$PWD/tests/fixtures/prism3p-state" \
  JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q \
  tests/test_legal3p.py tests/test_state_checker3p.py tests/test_state3p.py
```

The stage 1 regression and complete-suite commands below still apply.

## Files

| File | Final change |
| --- | --- |
| `epsilonjax/state.py` | Explicit descriptor dispatch for host allocation, validation and fixture reading; default remains v1/v760. |
| `epsilonjax/state3p.py` | V2 validation, three-seat history/safety/links, nuki visibility and ownership, terminal-man dora cycle, pin/sou-only canonicalization and compact tile mapping. Engine timing flags remain explicit. |
| `epsilonjax/shape3p.py` | SHA-verified gzip reader for all 11 native sections, structural size/bound checks, restricted-man distance/ukeire/waits, own nuki fifth-copy filtering, decoded scoring decompositions from the new resource. |
| `epsilonjax/data/hand-shape-3p.bin` | Unmodified pinned `epsilon-mahjong/src/main/resources/shape/hand-shape.bin`; compressed SHA-256 `05932e2f66903a9395dd1b5ca7d65d60d058b9f5d1a8bcf0a7bb79c7776236b4`. Existing v4 resource stays intact. |
| `epsilonjax/scoring.py` | Descriptor-selected native 3P decomposition view; extracted-North visible bonuses, optional supplied ura weights in declared stance. V760 defaults and its resource/view stay intact. |
| `epsilonjax/actions.py` | Descriptor-selected nuki after-hand, ninth 3P role/PASS index, NUKI_RESPONSE bases, TSUMOGIRI played-twin conversion. Original physical action ordinals stay at the boundary. |
| `epsilonjax/features3p.py` | Three-seat ladder/ranks/seat facts, tsumo-son, 200 ron honba, pao including earlier ankan, [1,0,-1] utility, exact wait/win projections, 40,000 target and continuing South 3 / West 3 progression. Checks progression after deposits. |
| `epsilonjax/tokenizer.py` | Explicit `variant=PRISM_3P` dispatch; v760 default path retained. |
| `epsilonjax/tokenizer3p.py` | All 15 3P inputs plus relation codes/masks/p0, physical-to-neural enum mapping, 31-key transitions, nuki transition, replacement draws-left reservation, wait-offered and riichi-declined-tsumo furiten. |
| `epsilonjax/policy.py` | Descriptor propagation through single/batched state policy and transition buckets; 3P raw greedy index plus played opaque engine ID. V760 keeps raw-ID behavior. |
| `tools/java/prism3p/Constructed3P.java` | Existing seven stage 1 recipes preserved; adds explicit RoundStart/dealer deal offsets, opaque-code choice, pass-claims helper for constructed stage 2 recipes. |
| `tools/java/prism3p/Corpus3P.java` | Isolates all 40 recipes. Captures setup/capture/choice/coverage/export failures with 1-based choice-attempt step, refused action, seat, all offered slots/actions and complete pre-attempt seat/actor state. Step 0 is setup. Successful scene traces record offered and selected actions. |
| `tools/java/prism3p/ConstructedState3P.java` | Stage 1 rows plus hand-written stage 2 walls/decisions: 63 distinct decisions and 21 real round endings expected. Deterministic ID-order completion of unspecified wall slots; no seeds, search or sampled play. |
| `tools/java/prism3p/StateCoverage3P.java` | Assert engine facts inside each isolated scene; aggregate role/kind coverage is checked after every recipe has been attempted. A bad assertion fails its scene. |
| `tools/java/prism3p/StateExport3P.java` | Rebased StateExport equivalent: only primitive engine observation state in version 2; NUKI handled separately from melds; source seats use `source.seat(author,3)`, never enum ordinals. Individual indicator red flags come from public SeatView physical IDs, since Observation retains only their aggregate suit mask. |
| `tools/java/prism3p/ScoreProbe3P.java` | Rebased ScoreProbe equivalent: after-hand counts/melds/red/nuki, shape distances/ukeire/waits, all available wait/stance/method/red scores including base/han/fu/yakuman. Cross-checks `WaitScoring` against `WaitScores`. |
| `tools/java/prism3p/Export3P.java` | Optional state/probe output shared with sibling exporter; original stage 1 entry point/output preserved. |
| `tools/java/prism3p/ExportState3P.java` | Exports successful scenes independently, at most eight rows per file, checkpoints `scenes.json`/manifest, prints all-scene summary, then exits 1 for partial output. A separate empty-event batch exercises that model branch. Failed-scene captured prefixes are withheld. |
| `tools/java/export_3p.sh` | Optional `--state` sibling entry point, compiles new helpers against pinned sources. Existing checksummed dependency bootstrap retained. |
| `tools/check_state_parity_3p.py` | Evaluates partial corpora per scene/row/phase. All tensor mismatches, wait probes, packed-input and state-derived FP32/BF16 results are independent checks. Checkpoints the report and continues after failures; incomplete coverage remains a nonzero, non-acceptance result. |
| `tests/test_state3p.py` | Version rejection, restricted tiles/resource and fifth-copy North, visible/ura North scoring, payments/progression/ties, ring rotation, external vmap, pin/sou metamorphism and played twins. Explicit corpus env var makes missing fixtures fail. |
| `notes/state-schema-3p.md` | Complete wire contract, enum namespaces, capacities, timing and policy interface. |
| `notes/prism-3p-stage2.md` | This per-file report, commands, acceptance and corpus map. |
| `README.md` | Stage 2 entry point and pending qualification status. |
| `NOTICE` | Native 3P resource/source attribution and retained third-party licenses; remove obsolete statement that no 3P table is shipped. |

The new state/feature/tokenizer modules are separate from the v760 algorithms.
Shared scoring/actions expose explicit descriptors and preserve their defaults;
the old schema, fixtures, resource, Java StateExport/ScoreProbe and tests remain
unchanged. There is no host sanma adapter, GRP runtime or duplicate evaluation
in this stage.

## Node commands in order

Linux x86-64, Python >=3.11, bash, curl, sha256sum, tar, unzip, make, CMake >=3.6,
C++17 compiler. Existing stage 1 bootstrap/cache can be reused. Allow roughly
5 GiB dependency disk, 8 GiB RAM, and up to tens of MiB of stage 2 fixtures.
Times below are **unmeasured planning estimates** on a CPU node.

1. Install (1–3 minutes if dependencies are cached):

```sh
cd EpsilonJAX
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
```

2. Export independent engine states, probes, packed observations and both
   precision references (2–8 minutes cached; 15–45 minutes for a cold JNI build):

```sh
tools/java/export_3p.sh tests/fixtures/prism3p-state --state
```

This writes `empty-state.npz`, `state-00-00.npz` through `state-39-00.npz`
for successful scenes (failures leave gaps), `schema.json`, `dependencies.txt`,
`corpus.json`, `scenes.json`, and `endings.json`. The manifest lists only this
run's successful files and their hashes; stale or partly written NPZs are never
loaded by the CLI. It pins Java helper source hashes as well. Re-export after
editing helpers. The stage 1 fixture directory is untouched. All recipes are
attempted before the exporter returns nonzero for a scene failure; the shell
wrapper writes its dependency receipt even on this partial failure. Compiler
or bootstrap failures still prevent a Java run. Failed recipes are not replaced
with random play or a different legal action.

3. Run stage 2 acceptance (5–20 minutes including initial JAX compilation):

```sh
.venv/bin/python tools/check_state_parity_3p.py \
  --fixtures tests/fixtures/prism3p-state --platform cpu \
  --report notes/prism-3p-state-parity.json
```

**Run this even when export returns nonzero.** In a shell/job using `set -e`,
capture both exit codes so a partial export still receives numerical review:

```sh
export_status=0
tools/java/export_3p.sh tests/fixtures/prism3p-state --state || export_status=$?
parity_status=0
.venv/bin/python tools/check_state_parity_3p.py \
  --fixtures tests/fixtures/prism3p-state --platform cpu \
  --report notes/prism-3p-state-parity.json || parity_status=$?
printf 'export=%s parity=%s\n' "$export_status" "$parity_status"
```

The checker prints one summary row per scene. `available_numeric_passed=true`
means all exported rows passed; `status=incomplete`/exit 1 means coverage is
still incomplete. Only `status=passed`/exit 0 qualifies stage 2. It evaluates
packed reference inputs even if state tokenization fails, and evaluates state
forward scores even when a tensor comparison or wait probe fails. Its JSON
report is checkpointed after each evaluated row/file. Inspect `scenes.json`
for constructor/choice failures, and the parity JSON's `scenes` for numerical
failures. Wall counters include public `live_left`, declared kans, extracted North,
and revealed indicators, plus live/replacement draws counted from each observed
wall decrement and draw event. Both refusing
seat state and the current actor's state are included, with all three seats'
counts/physical tiles/melds, riichi/furiten, waits/river, and last events.
The [scene legality audit](#follow-up-scene-legality-audit-after-the-first-node-failure) derives every scripted choice,
including the original pao river-furiten failure and repaired 1p/4p waits.

4. Recheck stage 1 against its already checked-in fixture bytes (1–5 minutes):

```sh
.venv/bin/python tools/check_parity_3p.py \
  --fixtures tests/fixtures/prism3p --platform cpu \
  --report /tmp/prism-3p-stage1-regression.json
```

5. Run all existing v760 and 3P tests plus stage 2 regression/metamorphic tests
   (5–15 minutes). Existing v760 weights must be present at the documented
   default `/var/tmp/epsilon-port/model/epsilon-prism-v760/m0/weights.bin`, or
   set `EPSILONJAX_WEIGHTS` to the node's copy before this command:

```sh
EPSILONJAX_3P_FIXTURES="$PWD/tests/fixtures/prism3p" \
EPSILONJAX_3P_STATE_FIXTURES="$PWD/tests/fixtures/prism3p-state" \
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q
```

`--platform cuda` or `--platform rocm` is available for later qualification with
the appropriate JAX installation. Java remains CPU. Keep the returned backend,
fixture hashes, dependency receipt, coverage, numeric errors and decisions in
the stage 2 report. The CLI fails on absent/old state fixtures; a missing corpus
never qualifies stage 2. A failure report is not an acceptance receipt.

## Acceptance

Every primitive state is validated and independently tokenized. All integer
categories, local index columns, transition codes, relations, active relation
words, token/action/transition masks and BF16-rounded writer scalars must match
**exactly**, including category and mask padding. Relation-word comparisons use
the active token pairs, since additional bucket padding has no reference words.
The reference packed tensor transport and raw BF16 bytes are also checked.
All FP32 exact fields require relative error **<=1e-6, absolute tolerance 0**;
p0 uses the same tolerance. No Java exact fields are copied into Python inputs.

Independent probes additionally require exact after-hand counts, fixed melds,
red ownership, nuki, distances, ukeire/waits and every available
base/han/fu/yakuman score. Impossible red winners and an unconfigured declared
stance are excluded exactly as the Java probe excludes them.

State-derived FP32 action scores require max absolute error **<=1e-4**; BF16
starts at the stage 1 **2e-2** bound. FP32 raw greedy and played choices must
agree in every case. BF16 disagreements are accepted as rounding only when the
disputed actions' FP32 gap is **<2e-3**, with both actions and the gap reported
under `near_ties`; all other disagreements fail. Padding scores must
be finite zeros. Real end receipts are checked against `Progression.next`'s
three-seat implementation; earlier-ankan pao tsumo must collect exactly 24,400
for a child / 32,400 for a dealer at two honba. Stage 2 is accepted only when the
state CLI, stage 1 regression and complete test suite all pass on the node.

## Constructed stratum map

Origin strings are in each NPZ's `PROVENANCE.decisions`; the CLI requires each
listed family. Source assertions check engine facts as well as names.

| Required stratum | Constructed scene / decision origin |
| --- | --- |
| All seven gates, all five kinds | Stage 1 rows retained: `empty/drawn-north/ankan/riichi/twins`, `response/pon/multiple-discards`, `empty/tsumo`, `nuki-response/ron/pass`, `empty/kyushu`, `turn/kakan`, `chankan/ron/pass`, `post-call-discard` |
| Discard/red twins | `empty/red-and-normal-discard-twins`; initial discard/riichi twins also retained |
| Pon with plain/red consumption and post-call discards | `pon/red-and-plain-consumption`, `pon/red-post-call-discards` |
| Drawn / non-drawn kita | `empty/drawn-north/ankan/riichi/twins`, `one-event/held-north` |
| Kita in riichi; drawn winning North declined | `riichi/drawn-north/decline-tsumo`, `riichi/kita-persistent-furiten` |
| Held/extracted North with an indicator bonus | `north-bonus/held-indicator-dora`, `north-bonus/extracted-indicator-dora`; West indicator points to North, held copies receive only the indicator han |
| Zero North rons | `one-event/held-north`, `two-nuki/replacement`: engine automatically advances to replacement TURN |
| One North ron | `nuki-response/ron/pass`; also `ippatsu/north-ron-before-pass` |
| Two North rons; nearest gets deposits/honba | `two-north-rons/seat1`, `two-north-rons/seat2`; actual both-ron ending with two honba and one initial deposit |
| Ippatsu before North claim / after all passes | `ippatsu/north-ron-before-pass`, `ippatsu/replacement-after-pass` |
| Pending kan dora, then kita, hidden during North ron | `pending-dora/kita-turn`, `pending-dora/north-ron-hidden`, `pending-dora/revealed-before-replacement`; open-kan counterpart `daiminkan/response`, `daiminkan/pending-kita`, `daiminkan/post-kita-replacement` |
| Eight shared kan+nuki replacements | `eight-replacements/kita-0`..`kita-3`, `eight-replacements/kan-1`..`kan-4`; all four kans by the same player |
| Near-haitei riichi on a replacement | `near-haitei/before-kita`, `near-haitei/riichi-on-replacement`; fixed discard-every-live-draw/pass-all-claims script, wall 6 then 5 |
| Fifth-copy North wait; empty riichi projection | `fifth-copy-north/riichi-discard-with-no-wait`: three extracted North plus one concealed, discard 1s to shape-tenpai |
| Restricted-man shanten / ukeire, pairs | `restricted-man/shape-0`..`shape-2` (four 1m / four 9m / terminal pairs) |
| Tsumo-son, 200 ron honba | Child/dealer pao tsumo and split ron at two honba, plus all `progression/` wins and independent payment regression tests |
| Pao with earlier ankan | `pao/earlier-ankan/child-tsumo-two-honba`, `dealer-tsumo-two-honba`, `child-split-ron-two-honba`, `dealer-split-ron-two-honba` |
| South 3 / West 3 continuation and passing | `progression/round-5/case-{0,1}/winner-{0,2}` and `round-8/...`; own first discard occurs before the winning draw to avoid first-draw yakuman |
| Bust, including before target logic | `progression/round-{5,8}/case-2/winner-2` (seat 0 starts at 100 points) |
| Initial-seat ties and 40,000 threshold | `progression/round-{5,8}/case-3/winner-{0,2}` (40k/40k/25k); raw three-way ties also in case 1 |

No requested stratum has been replaced with sampled play. There cannot be an
observable **zero-option NUKI_RESPONSE** through this public API: `Window.finish`
removes empty response slots and `Transitions.respondToKanOrNuki` immediately
passes and draws when there are none. The zero-ron recipes therefore export the
following TURN. Likewise, an ankan robbery decision is unavailable in this Java
engine (`Transitions.ankan` directly reveals/draws); it is a disclosed host-rule
difference, not a fabricated 3P fixture. No fixture claims otherwise.

## What source reading cannot establish

The pinned Java source settles the rule formulas and public API behavior above.
It cannot establish that the new helpers compile, every proposed wall reaches
its asserted decision, or the new JAX path matches the independent output.
Those remain **node-run questions**, with hard assertions and no fallback to
random play. FP32 accumulation, exact-feature rounding near zero, BF16 error
and near-tie decision agreement also require measurement. The stage 1 receipt
qualifies only the previous packed-input forward path.

The four host differences already recorded in `prism-3p-scope.md` remain for
stage 3: ankan robbery, pao attribution after earlier ankan, missed riichi tsumo
on kita, and temporary-furiten lifetime. This work reproduces the pinned Java
features; it does not silently change a host engine's legal actions or rules.

## Follow-up: scene legality audit after the first node failure

The refused ron was **discard furiten, not missing yakuman**. In the old pao
recipe, after white ankan, green pon and red pon, the concealed tail was
`123p99s`. The forced post-pon discard was `9s`, leaving a `9s` tanki; the later
`9s` ron was forbidden by `WinLegality.claimable` because the wait intersected
seat 1's own river. With no response offered, the engine could advance to the
next TURN. The recipe now starts with tail **`23p99s1z`**, discards **East** after
red pon, and wins **1p** from the `1p/4p` wait. Its river is `8p,8s,East`, disjoint
from both waits. Both child/dealer, ron/tsumo recipes use this tail; all still
have one daisangen yakuman and the same pao/payments. A scene-local check also
requires the ron wait to include 1p with neither missed-win nor river furiten.
No production engine, legality/scoring rule, or action substitution was changed.

The authorities below are pinned under
`epsilon-mahjong/src/main/java/com/epsilon/mahjong/`:

- `engine/Legal.java`: `turn`, `postCall`, `addKans`, `mayRiichi`,
  `addRiichiDiscards`, `nineTerminals`, `addDiscards`. Turn discards must be
  held and match red/tsumogiri selection; post-pon discards cannot be the called
  kind. Ankan needs four copies, fewer than four existing kans, and live wall.
  Nuki needs North/live wall, and in riichi must be the drawn North. Riichi
  needs menzen, >=1,000 points, wall >=3, and a raw shape wait after discard.
- `engine/WinLegality.java`: `ron`, `claimable`, `tsumo`, `setTsumo`, `pao`,
  `liable`; a ron needs a shape wait, yaku, no missed-win flag, and no wait in the
  entire own river. Tsumo does not test ron furiten. Nuki ron adds no chankan
  han; added-kan ron does. Pao includes earlier ankan when counting dragon sets.
- `engine/Steps.java`: `discard`, `call`, `ankan`, `kakan`, `nuki`.
  A non-riichi own discard clears temporary missed-win furiten unless following
  a reverse call; drawn North completing a riichi hand can be extracted but
  then sets persistent missed-win furiten. Calls/kan/nuki alter physical tiles
  exactly as the specified actions require.
- `engine/Window.java`: `open`, `addRon`, `addCalls`, `finish`,
  `closeWithoutRon`, `missed`. Every retained response decision has PASS. Empty
  slots disappear; the engine advances automatically if all slots are empty.
  Passing a shape wait sets missed-win even when it had no yaku.
- `engine/Transitions.java`: `deal`, `afterKanOrNuki`; deal positions are offsets
  from `(round % 3)`, which is exactly why the builder uses
  `floorMod(absoluteSeat-round,3)`. All-pass kita clears ippatsu and reveals a
  pending kan indicator before replacement. `Wall.rinshanPosition` supports
  eight shared kan+nuki replacements at distinct positions.

The following table has **one row per registered scene (40 total)**. `D(t)`
means the explicitly specified ordinary discard of held tile t; `TD(t)` is
that seat's just-drawn tile (matching its red flag). Every explicit/automatic
`passResponses()` commit occurs only at RESPONSE/CHANKAN/NUKI_RESPONSE, where
PASS is supplied by `Window.finish`. No unspecified call is taken. Walls use
only the recorded streams and physical-ID fill; no search or sampled decisions.
All stated hands contain 13 dealt tiles; no type exceeds four physical copies.
For quad 9m, initial indicator 1m is used; other initial indicators are 9m except
North-bonus's West. Normal 5p/5s counts exclude their one red copy.

| Scene | Legality of every scripted choice / captured decision |
| --- | --- |
| `north` | Initial drawn North and subsequent held North are each present on non-riichi TURN with wall 54/53; NUKI is legal; opponents are not North-tenpai, so replacements 9s/E return TURN. The initial quad 1p permits ankan; discarding White gives 6s/9s tenpai for riichi. |
| `kyushu` | Capture only: all 13 distinct terminals/honors are dealt, first draw 2p, no interruption or own discard; `nineTerminals` permits kyushu. |
| `tsumo` | Capture only: drawn 1s completes `123456789p111s33z`; closed tsumo/ittsu and initial-draw yakuman supply yaku, with no earlier river. |
| `twins` | Capture only: held red 5p and held plain 5p plus drawn plain 5p permit red tedashi, plain tedashi and plain tsumogiri; no physical fifth 5p is used. |
| `pon` | Seat 0's D(1m) is held, not drawn North; seat 1 holds two 1m on RESPONSE, is not in riichi, and wall is live; PON consumes them and leaves legal non-1m POST_CALL discards. No win is scripted. |
| `nuki-ron` | TD(9p), riichi TD(S), TD(8p) are the recorded draws; seat 1 remains closed on E/N shanpon with >=1,000 points/wall>=3. Its river S misses both waits, opponents never pass E/N, and riichi supplies North-ron yaku after seat 0 extracts its recorded drawn North. |
| `kakan` | D(E), TD(2p), PON(2p), D(S), TD(8p), TD(E), KAKAN(2p) each use held/recorded tiles in TURN/RESPONSE/POST_CALL order; actor 0's pon receives its fourth 2p. Seat 2's 2p/5p wait has no ordinary-ron yaku on the earlier 2p, but its own later TD(E) clears temporary furiten; its river E misses both waits, and chankan supplies ron yaku. |
| `two-north-rons` | Seat 0 holds the drawn North and can extract on TURN. Seats 1/2 each hold four sets plus a North singleton, with empty rivers/no missed wins; seat 1 has round-East triplet yaku and seat 2 has own-West triplet yaku. Both RON choices are legal at the same NUKI_RESPONSE. |
| `red-pon` | Seat 0's held plain 5p D is not its drawn 8s. Seat 1 has red 5p plus two plain copies, so both PON selections are offered; AKA PON consumes red+plain, and POST_CALL retains non-5p discards. |
| `daiminkan` | Seat 0 D(1p) is held rather than drawn 2p; seat 1 holds the other three 1p, is not in riichi, and live wall/kans permit DAIMINKAN. Replacement North permits NUKI on TURN; no opponent waits North, so the pending indicator is revealed and 7s replaces it. |
| `ippatsu` | Recorded TD(9p), riichi TD(S), TD(8p) leave seat 1 on E/N with river S and no missed E/N. Seat 0's drawn-North NUKI permits its riichi/ippatsu ron; explicit PASS is legal and clears ippatsu before 5s replacement. |
| `riichi-north` | Riichi TD(S) leaves E/N tenpai; other TD(8p)/TD(9p) miss the waits. Drawn North completes a riichi tsumo but may legally be extracted; no wait-preservation test applies to nuki. `Steps.nuki` sets persistent missed-win furiten before 5s replacement. |
| `north-bonus` | First drawn North is held on TURN and can be extracted while not in riichi, even though initial tsumo was possible. Opponents have no North wait; 1s replacement returns TURN with two held North plus one extraction. West indicator supplies North dora; bonuses alone are never used as ron yaku. |
| `pending-dora` | D(E), TD(2p), PON(2p), D(S) use held tiles; optional South daiminkan responses PASS. TD(8p), TD(E) restore the planned turns; the latter clears seat 2's earlier temporary 2p furiten. KAKAN uses the fourth 2p; its chankan response PASS yields North replacement. NUKI is legal; seat 1 has South-triplet yaku, North tanki and river 2p/8p, so its North RON/PASS response is valid before the pending indicator flips. |
| `eight-replacements` | Four NUKI choices each hold the current drawn North and have live wall. Replacement 2p, then 3p/4p, makes each next 1p/2p/3p/4p ankan a held quad with existing kans 0/1/2/3; all four belong to one player, avoiding multi-player four-kan abort. Eight replacements reduce wall 54 to 46. |
| `fifth-copy-north` | Three non-riichi NUKI choices remove held North and draw recorded 1s copies, giving four 1s and one North after the third. Discarding 1s leaves four sets plus North singleton; raw `addRiichiDiscards` permits riichi despite the fifth-copy wait after counting three extractions. Only NUKI, not riichi, is scripted. |
| `restricted-man/shape-0` | Capture only: four 1m/two 9m and drawn 8p are physically available; 9m indicator is the third 9m. Initial TURN ordinary discards are held. |
| `restricted-man/shape-1` | Capture only: two 1m/four 9m and drawn 8p; the indicator is deliberately 1m, avoiding a fifth 9m. Initial TURN has held discards. |
| `restricted-man/shape-2` | Capture only: terminal pairs, pin/sou pairs and single White plus drawn 8p; 9m indicator is the third copy. Initial TURN has held discards. |
| `near-haitei` | Every normal draw is immediately TD with its actual red flag; claims PASS, preserving all dealt hands. ID-order fill puts 48 remaining suited/man tiles before East, so draw 49 is seat 0's East with wall 6. Held-North NUKI returns recorded North with wall 5. Riichi D(E) is now non-tsumogiri, held/closed, affordable, and leaves E/N tenpai; discard furiten is allowed for a riichi declaration. |
| `pao/earlier-ankan/child-tsumo-two-honba` | Round 0 prefix TD(7p), then seat 1 white ankan, D(8p), green pon/D(8s), red pon/D(E), and opponent TD(2p), TD(3s) use held/recorded tiles with allowed post-pon discards. Draw 1p completes `123p99s` behind three dragon sets: daisangen enables TSUMO; earlier white ankan counts and seat 2's red feed is liable. |
| `pao/earlier-ankan/child-split-ron-two-honba` | Same child sequence through D(E), then seat 2 TD(2p) and seat 0 TD(1p); seat 1 waits 1p/4p with river 8p/8s/E, no missed wait, and daisangen yaku. RON is legal, with discarder 0 different from liable seat 2. |
| `pao/earlier-ankan/dealer-tsumo-two-honba` | Round 1 deals to dealer/seat 1 first, so no seat-0 prefix is needed; all subsequent white-kan/green-pon/red-pon/discard choices are the same held tiles as the child scene. Recorded 1p completes daisangen for legal dealer TSUMO. |
| `pao/earlier-ankan/dealer-split-ron-two-honba` | Round 1 begins at seat 1; after the same calls and junk discards, wait 1p/4p is disjoint from river 8p/8s/E and no earlier 1p/4p was passed. Seat 0's TD(1p) supplies a legal daisangen RON with seat 2 liable. |
| `progression/round-5/case-0/winner-0` | Dealer 2 TD(8p), seat 0 TD(8s), seat 1 TD(9p), dealer TD(7p) are recorded; seat 0 draws 3z to complete its West triplet/E pair, closed tsumo supplies yaku, and its own prior discard excludes first-draw yakuman. Points 39k/33k/33k are irrelevant to win legality. |
| `progression/round-5/case-0/winner-2` | Recorded TD(8p), TD(8s), TD(9p), then dealer 2 draws 3z to complete West triplet/E pair; closed tsumo is legal after its first discard, with no ron-furiten restriction. |
| `progression/round-5/case-1/winner-0` | Same four recorded TD choices and closed 3z TSUMO as winner-0 case 0; equal 35k starting points affect ranks/progression only. |
| `progression/round-5/case-1/winner-2` | Same three recorded TD choices and closed dealer 3z TSUMO as winner-2 case 0; all 35k scores preserve win legality. |
| `progression/round-5/case-2/winner-0` | Same four TD choices and closed 3z TSUMO; the winner's 100 starting points prohibit riichi but do not prohibit ordinary discards or tsumo. |
| `progression/round-5/case-2/winner-2` | Same three TD choices and closed dealer 3z TSUMO; seat 0's 100 points do not affect offered actions, and its bust is judged only after settlement. |
| `progression/round-5/case-3/winner-0` | Same four TD choices and closed 3z TSUMO; 40k/40k/25k starting ties affect ranking, not hand legality. |
| `progression/round-5/case-3/winner-2` | Same three TD choices and closed dealer 3z TSUMO; the tied other seats preserve legal choices and remain a progression/rank case. |
| `progression/round-8/case-0/winner-0` | Same four held, recorded TD choices followed by closed 3z TSUMO; West round additionally makes the completed West triplet yakuhai. Own prior discard excludes first-draw yakuman. |
| `progression/round-8/case-0/winner-2` | Same three held TD choices followed by closed dealer 3z TSUMO; West-round yakuhai and menzen tsumo supply yaku, independently of target/progression logic. |
| `progression/round-8/case-1/winner-0` | Same four TD choices/closed 3z TSUMO, with West-triplet round yaku; equal 35k scores affect only ranks and continuation. |
| `progression/round-8/case-1/winner-2` | Same three TD choices/dealer 3z TSUMO, with West-triplet round yaku; no legality depends on the equal starting scores. |
| `progression/round-8/case-2/winner-0` | Same four TD choices/closed 3z TSUMO; West-triplet yaku is present and a 100-point winner may still tsumo. |
| `progression/round-8/case-2/winner-2` | Same three TD choices/dealer 3z TSUMO; West-triplet yaku is present, and seat 0's later bust is a settlement result, not a pre-win illegality. |
| `progression/round-8/case-3/winner-0` | Same four TD choices/closed 3z TSUMO; West-triplet yaku is present and raw-score ties do not alter legal actions. |
| `progression/round-8/case-3/winner-2` | Same three TD choices/dealer 3z TSUMO; West-triplet yaku is present and the tied other seats test final-kyoku dealer continuation. |

All successful cases remain independent Java engine fixtures. A source proof is
not a replacement for the next node run: the new per-step offered/selected
trace and failure snapshots establish whether each asserted recipe was reached.
