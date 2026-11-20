# EpsilonJAX

Unofficial JAX port of Epsilon-Prism (KoutaChan/Epsilon, commit 6a3698f), GPL-3.0; Epsilon-Prism v760 weights © KoutaChan, MIT

The standalone policy implements game-state features and inference for the released v760 model. Runtime dependencies are JAX and NumPy, with the hand-shape table shipped in the package. Java is used only for independent fixture generation. The full GPL-3.0 text is in LICENSE; NOTICE and LICENSES preserve the upstream weights, ShantenNumber and Nyanten notices.

The separate [3P stage 1 port](notes/prism-3p-stage1.md) adds explicit v413
weights and packed-input model inference. Its Java export and numerical
qualification must run on a Linux node. The [3P stage 2 implementation](notes/prism-3p-stage2.md)
adds the [version-2 state boundary](notes/state-schema-3p.md), restricted-man
resource, rules, features and tokenizer. Stage 2 numerical acceptance is pending
the documented node run; the existing stage 1 receipt remains separate.

## Install and run

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[test]'
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  nice -n 19 .venv/bin/python -m pytest tests/test_optimization.py -q
JAX_PLATFORMS=cuda .venv/bin/python tools/check_parity.py  # cluster qualification
```

Tests default to the supplied `/var/tmp/epsilon-port/model/epsilon-prism-v760/m0/weights.bin`. Set `EPSILONJAX_WEIGHTS` to use another location. The reporting script accepts `--weights`. Weights and downloaded dependencies live outside the tracked source tree.

```python
import jax
import numpy as np
from epsilonjax.batch import from_host
from epsilonjax.model import forward
from epsilonjax.weights import load

params = jax.device_put(load('/path/to/epsilon-prism-v760'))
with np.load('tests/fixtures/recorded.npz', allow_pickle=False) as fixture:
    batch = from_host(fixture, events=112, transitions=32, actions=32)
infer = jax.jit(forward, static_argnames=('bf16',))
output = infer(params, batch)
print(output.scores, output.chosen)
```

`load` accepts the policy directory, its `m0` directory, or `weights.bin`. It validates all 84 saved tensor names and shapes and the 1,939,604-parameter total. The returned nested pytree has 66 inference tensors and 1,766,610 parameters. ReadingHeads and OutcomeHeads are validated while reading the stream. The returned pytree contains the seven inference blocks. A sibling `model.json`, when present, must match the v760 architecture and schema fingerprints.

## Packed exact features and adaptive transition capacity (2026-11-18)

The engine adapter should call `policy.decide_batch(params, states, active=mask)`
inside its fixed row bucket. It measures `actions.layout`'s real transition count,
takes the maximum over actual rows and uses **one scalar switch outside vmap**
to select 32/64/128/192/352 transitions. A vmapped switch would execute every
capacity branch. All branches return the same action-shaped `Decision`, now
including `transition_count` and `transition_capacity`; callers must fail if the
count is empty or exceeds capacity. `decide(..., transitions=N)` remains the
fixed-capacity diagnostic entrance, with the same metadata. Buckets are static
configuration; the final bucket must cover 11 slots per legal row. The default
352 = 32 legal rows times at most 11 physical post-call discards, so an observed
corpus maximum never silently truncates a valid decision.

Read-only audit of the retained Java `phase2-full` corpus: **2,986 decisions**,
mean **10.1685**, p99 **19**, max **39**; **2,983** fit 32 and **3** need 64.
The 59 committed decisions, including constructed edges, have max **43**.
These are existing engine fixtures, not a new game run or learned-policy
occupancy claim. `tools/transition_capacity.py FIXTURES --output report.json`
reproduces the count audit using only retained arrays. Native play reports its
own exact histogram through the consuming driver.

Transition features run in blocks of **8**. Actual waiting-tile scores are
packed into fixed jobs, with spill handled by a device loop. This replaces
the serial 34-tile scoring map, and never drops a waiting tile. The
`batching.guarded` custom-vmap rule follows AlphaJongJAX 4f6fd3c: table operands
remain unbatched, only small results are scattered. The existing per-suit
shanten/decomposition tables and CRC remain unchanged. Shared jitted lookups
and scoring kernels reuse those table arguments. Hit chances use exact integer
polynomials and local fp64 division; ScoreLadder compares closed-form winner
gains/loser payments instead of 15 Python-shaped settlement branches. Suit
decomposition gathers, triplet masks and ittsu tests are vector operations.
Yaku, fu, scoring candidate order, action twins and policy coefficients are
unchanged.

Permitted local proxy, same JAX 0.11.0, B32, single CPU core, nice 19:

| Proxy | f3ff6e5, T192 | Optimized common T32 branch |
|---|---:|---:|
| Static FLOPs / decision | 435,867,584 | 279,095,488 |
| Static bytes accessed / decision | 254,387,040 | 370,396,352 |
| Largest individual tensor, whole batch | 122,683,392 bytes | 39,845,888 bytes |
| Batched immutable lookup payloads | e.g. `[32,1953125]`, `[32,23533,19]` | none |
| ScoreLadder FLOPs / decision | 18,046 | 7,066 |
| ScoreLadder bytes / decision | 274,783 | 97,606 |

See `reports/optimization-summary.json` and the component reports. Lowering is
not compilation. The common branch has lower FLOPs and smaller individual
tensors but **higher static byte traffic** after vectorization. Cost analysis
does not model dynamic active-job counts, loop trips, launch overhead, fusion
or allocation reuse. The largest tensor is not compiled peak temporary memory;
the full adaptive graph also contains the larger, rarely needed T352 branch.
No GPU speedup or full-network parity is claimed from this proxy.

```sh
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  nice -n 19 .venv/bin/python tools/lowered_cost.py \
  --batch 32 --transitions 32 --output /tmp/epsilon-cost.json
# --stage shape|scoring|ladder isolates features; --adaptive lowers all buckets.
```

The seven new tests use hand-written hands, exact hit fractions, packed-job
spill/padding, a scalar-payment oracle and a stub neural readout for bucket
selection. They take about 2.2 seconds on CPU. They never compile or execute
the real network, and no games were played locally. Existing Java/full-network
parity receipts below describe the original port; run `tests/test_state_parity.py`
and `tests/test_network_parity.py` with GPU JAX on the cluster to qualify this
optimized revision. The host GPU profile supplies stage tags for layout,
history, shanten/ukeire, scoring, exact projections and the network, together
with real transition-capacity usage.

`forward` accepts a dense pytree with a leading decision axis. `forward_one` accepts one row and supports an external `jax.vmap`. `from_host` converts the packed Java tensors to these dense rows and rebases action/transition indices. Its capacities default to each batch's maxima. Explicit event, transition and action capacities provide reusable static bucket sizes. Event buckets of 0, 32, 64 and 112 cover the natural network sizes. The tests exercise 112-event padding and zero-event input. Action and transition masks exclude the unused slots. `to_host` reconstructs the original packed tensors and global index columns.

The input keys follow `InputSchema.Tensor` in `tools/java/schema.json`. Category, scalar, exact and index fields retain their Java names. `RELATION` becomes the dense `[batch, 39 + events, 9]` attribute array. Additional keys are `RELATION_CODES[batch,S,S,2]`, `TOKEN_MASK[batch,S]`, `TRANSITION_MASK[batch,T]`, `ACTION_MASK[batch,A]` and `PRIOR[batch,A]`. `PRIOR` carries Java's p0 for exact score ties. Scalar tensors are fp32 representations of the bf16 values already written by Java's HostBatch. The output scores have shape `[batch,A]`, with zero padding, and chosen indices have shape `[batch]` in the original legal-action order.

## Forward and source mapping

All source references below refer to 6a3698f. The Java package prefix is `com.epsilon.prism`. Every ported source file carries its source names and dated modification notice.

| File | Lines | Java sources and behavior |
| --- | --- | --- |
| `epsilonjax/model.py` | 210 | `model/TokenEmbedding`, `FieldPack`, `EncoderLayer`, `CandidateLayer`, `DiscardValue`, `ValueGraphHead`, `Context`, `RmsNorm`, `PrismNetwork`, `Precision`, `core/Greedy` |
| `epsilonjax/weights.py` | 192 | `model/PrismNetwork` and the DJL `saveParameters` stream, strict shapes and counts |
| `epsilonjax/batch.py` | 98 | `input/HostBatch`, `model/NetworkInputs`, `BatchIndex`, packed/dense layout and representative actions |
| `epsilonjax/schema.py` | 50 | `input/InputSchema`, `TokenLayout`, `model/FieldPack`, frozen exported layout constants |
| `epsilonjax/relations.py` | 51 | `model/RelationClass`, independent integer relation-code recomputation |
| `tools/java/Export.java` | 229 | Original `ObservationWriter`, `Tokenizer`, `HostBatch`, `RelationClass`, `FrozenNetwork`, `Prior`, `Greedy` APIs |
| `tools/java/MjaiRequest.java` | 68 | `client/riichi/MjaiRoundState`, `MjaiTiles`, legal-action decoding and reach expansion |

The network embeds the four token kinds, applies two pre-RMSNorm relation-attention/SiLU layers, limits the second layer's queries to the first 39 tokens, applies final RMSNorm and the candidate tileEntry/cross-attention/FFN layer, and composes the structured value graph. Relation bias reads all seven packed nibbles through each layer's learned 112×8 table. Candidate attention uses both learned 109-row codeKey/codeValue tables. The heads implement B, all six gated deltas, representative-transition softmax aggregation at temperature 0.01, the discard/riichi pivot, PASS=0 and the per-role base rules. Greedy selection compares s, p0 and legal index, including Java's NaN comparison behavior.

`bf16=True` follows `Context.java` compute rounding. Linear operands and bias use bf16, with fp32 accumulation and a single output rounding. Residuals, normalized outputs and SiLU outputs use bf16. Attention statistics, RMSNorm statistics and gains, pooling, and B/delta/s arithmetic use fp32. Attention uses plain einsum with highest precision. CPU execution also supports this option. The supplemental Java reference forces `Pass.inference(Precision.BFLOAT16)` on CPU. GPU hardware/kernel parity remains a follow-up validation step.

## Java export and regeneration

```sh
.venv/bin/python tools/regenerate_fixtures.py
# Use an alternate read-only input tree and a separate output directory.
.venv/bin/python tools/regenerate_fixtures.py \
  --inputs /path/to/epsilon-port --output .cache/regenerated --rounds 3
```

The script compiles the Java export helpers with the unmodified release jar on the classpath and checks its SHA-256. `tools/setup_java.sh` installs a pinned Temurin JDK 21, CPU libtorch 2.11.0 and the author's DJL JNI into ignored `.cache/`. Downloads have pinned checksums. The JNI is compiled from KoutaChan/djl-rocm commit `44249bdaf5b4b223508abe49035fb1b92e9f3b4b`, the 0.40.4 version available when the jar was built. The CPU build uses `nice -n 19`, two compilation jobs and `-O1`. Linux x86-64, curl, tar, unzip, CMake and a C++ compiler are required by this bootstrap.

The exporter replays every request in `one.json` through the jar's `MjaiRoundState`. Its eight entries become eight decisions. Reach expands at its original position using the jar's riichi-discard generator. For extra gameplay, it constructs three `GameEngine` instances with wall seeds 760, 761 and 762 and four jar `HeuristicPlayer` seats each. It advances the first round of each game through `stepHanchan` and `commitDecisions`. These rounds contain 85, 70 and 61 decisions. Sampling retains new decision-kind/action-type signatures and nontrivial decisions at positions divisible by 37, producing 12 additional decisions. Four controlled MJAI cases in `tools/java/edge_requests.json` supply nine-terminals abort, concealed kan, added kan and ron contexts. The jar's `ActionGenerator` generates their complete legal lists.

Each group is captured with `ObservationWriter`, planned into a batched `HostBatch`, and filled by the original `Tokenizer`. The exporter creates `NetworkInputs`, dumps every tensor and its raw HostBatch bytes, recomputes the relation words with the original `RelationClass`, and runs `FrozenNetwork.scores` on `Device.cpu()`. Original `Prior.compute` and `Greedy.argmax` produce p0 and chosen indices. Supplemental BF16 scores and chosen indices come from the same `PrismNetwork` with its BF16 inference precision on CPU. A minimal NPY writer inside a ZIP produces standard `.npz` files. Provenance records the source commit, decision origin and legal-action strings. The release jar and the read-only input tree retain their original contents.

The schema can be inspected without loading a native engine.

```sh
.cache/jdk/bin/java -cp .cache/java:/path/to/release.jar \
  com.epsilon.prism.model.Export --schema
```

Regeneration stages complete exports under `.cache/` before installing the generated fixture files. Regenerated array contents are deterministic. ZIP timestamps can vary.

## Original port parity results (before these optimizations)

CPU checks on 2026-11-16 used JAX 0.12.0.1, NumPy 2.5.5 and pytest 9.2.0 under `nice -n 19`. All 19 tests passed. Four compressed fixtures occupy approximately 144 KiB and cover 24 decisions and 245 legal actions.

| Fixture | Decisions | Actions | fp32 max absolute delta s | fp32 chosen agreement |
| --- | --- | --- | --- | --- |
| `recorded.npz` | 8 | 83 | 2.42143869e-8 | 8/8 |
| `engine-00.npz` | 6 | 52 | 1.49011612e-8 | 6/6 |
| `engine-01.npz` | 6 | 49 | 1.86264515e-8 | 6/6 |
| `edges.npz` | 4 | 61 | 1.90734863e-6 | 4/4 |

The overall fp32 maximum is **1.90734863e-6**, below the required 1e-4. Chosen actions agree **24/24**. All HostBatch integer fields, transition codes, masks, recomputed relation codes and reconstructed raw bytes agree exactly. Coverage includes all eight action roles, all six gates, multi-transition calls, representative twins, empty event sequences, mixed event lengths and post-call discards. Tests additionally check jit, external-vmap-compatible single-row execution, static padding, tie-breaking, parameter totals, truncated weights and corruption in inference and training-only tensor shapes.

The supplemental bf16 CPU comparison has max absolute delta s **0.0176506042** and chosen agreement **24/24**, using a 2e-2 tolerance. The largest error occurs in the nine-terminals case, whose score is about -7.9. This is a CPU rounding check against Java's BF16 mode. The phase 1 fp32 acceptance test always uses the 1e-4 tolerance.

## State-to-action interface

The [versioned state schema](notes/state-schema.md) defines a complete per-seat decision using fixed-shape arrays: round facts, scores, concealed hand and drawn tile, melds, the entire public event ring, and a padded legal-action list in engine order. Engines supply rule facts, not precomputed neural features or win settlements.

```python
from epsilonjax.state import validate
from epsilonjax.policy import decide_batch
import jax.numpy as jnp

state = validate(engine_adapter_state)
states = jax.tree.map(lambda value: jnp.asarray(value)[None], state)
policy = jax.jit(decide_batch)
result = policy(params, states, active=jnp.array([True]))
overflow = jnp.any(result.transition_count > result.transition_capacity)
# Accumulate overflow on device and inspect at an existing hand/run boundary.
print(result.chosen[0], result.engine_action[0])
# Stack states with identical capacities; the engine keeps active masks on device.
```

`tokenize` also exposes the intermediate dense row for inspection. Tokens, ages, links, suit canonicalization, safety, shanten/ukeire, hit probabilities, ScoreLadder, utility, all exact features, 39-key transition codes, twins, bases, p0, yaku/fu scoring and selection run on device. The local fp64 contexts reproduce Java's explicit double arithmetic for hit probabilities and p0; the network remains fp32. There is no scoring callback or NumPy fallback. Host work is validation and one-time table/weight loading. No evaluator or private code is required.

Regenerate a large independent corpus and run state-driven parity:

```sh
nice -n 19 .venv/bin/python tools/regenerate_fixtures.py \
  --all-decisions --rounds 4 --output .cache/phase2-full
nice -n 19 .venv/bin/python tools/regenerate_fixtures.py \
  --phase2-edges --rounds 0 --output .cache/phase2-edges
nice -n 19 .venv/bin/python tools/check_state_parity.py \
  --fixtures .cache/phase2-full --additional-fixtures .cache/phase2-edges \
  --transitions 64 --output .cache/phase2-parity.json
```

The large corpus plays complete seeded hanchans with the jar's own engine and four HeuristicPlayer seats, exporting every decision. It is not a distributional strength evaluation of the learned policy. The committed subset is small; `tests/fixtures/state/edges.npz` adds rare branches and independent wait-scoring probes. State tests check all integer and scalar fields, every relation/transition code, exact-feature relative error <= 1e-6, and chosen-action agreement with Java gaps below 2e-3 counted separately. See [phase-2 validation](notes/phase2-parity.md) for counts, coverage and source mapping.
