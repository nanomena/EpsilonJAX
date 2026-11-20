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
| `tools/java/prism3p/ConstructedState3P.java` | Stage 1 rows plus hand-written stage 2 walls/decisions: 63 distinct decisions and 21 real round endings expected. Deterministic ID-order completion of unspecified wall slots; no seeds, search or sampled play. |
| `tools/java/prism3p/StateCoverage3P.java` | Assert actual engine facts for critical strata and all nine roles/five decision kinds, before writing fixtures. A mislabeled/unreachable recipe fails the export. |
| `tools/java/prism3p/StateExport3P.java` | Rebased StateExport equivalent: only primitive engine observation state in version 2; NUKI handled separately from melds; source seats use `source.seat(author,3)`, never enum ordinals. Individual indicator red flags come from public SeatView physical IDs, since Observation retains only their aggregate suit mask. |
| `tools/java/prism3p/ScoreProbe3P.java` | Rebased ScoreProbe equivalent: after-hand counts/melds/red/nuki, shape distances/ukeire/waits, all available wait/stance/method/red scores including base/han/fu/yakuman. Cross-checks `WaitScoring` against `WaitScores`. |
| `tools/java/prism3p/Export3P.java` | Optional state/probe output shared with sibling exporter; original stage 1 entry point/output preserved. |
| `tools/java/prism3p/ExportState3P.java` | Sibling state exporter, batches of at most eight rows, schema/provenance plus real ending receipts. A separate empty-event batch exercises that model branch. |
| `tools/java/export_3p.sh` | Optional `--state` sibling entry point, compiles new helpers against pinned sources. Existing checksummed dependency bootstrap retained. |
| `tools/check_state_parity_3p.py` | Strict no-skip node acceptance: state-derived tensors/masks/codes/exacts/p0, independent after-hand/shape/wait probes, FP32/BF16 scores and both decisions, coverage and ending/progression validation, report and nonzero failure exit. |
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

This writes `empty-state.npz`, `state-00.npz` through `state-07.npz`,
`schema.json`, `dependencies.txt`, `corpus.json`, and `endings.json`. The corpus
manifest pins output hashes and the Java helper source hashes; re-export after
editing helpers. It does not regenerate
`tests/fixtures/prism3p/`. Any illegal recipe, tile shortage, absent assertion,
oracle disagreement or compile failure stops export. Do not replace a failed
constructed recipe with a random walk.

3. Run stage 2 acceptance (5–20 minutes including initial JAX compilation):

```sh
.venv/bin/python tools/check_state_parity_3p.py \
  --fixtures tests/fixtures/prism3p-state --platform cpu \
  --report notes/prism-3p-state-parity.json
```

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
starts at the stage 1 **2e-2** bound. **Both raw greedy and played choices must
agree in every case**, including near ties. Top-two representative gaps below
2e-3 are reported separately, without relaxing agreement. Padding scores must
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
