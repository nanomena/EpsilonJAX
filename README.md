# EpsilonJAX

Unofficial JAX port of Epsilon-Prism (KoutaChan/Epsilon, commit 6a3698f), GPL-3.0; Epsilon-Prism v760 weights © KoutaChan, MIT

Phase 1 implements tensor-driven inference for the released v760 model. The Python runtime dependencies are JAX and NumPy. Java supplies the game-state features and the reference outputs in the committed fixtures. The full GPL-3.0 text is in LICENSE. NOTICE contains the upstream weights copyright and full MIT text, plus the phase 2 third-party tracking notes.

## Install and run

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[test]'
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  nice -n 19 .venv/bin/python -m pytest -q -s
.venv/bin/python tools/check_parity.py
```

Tests default to the supplied `/var/tmp/epsilon-port/model/epsilon-prism-v760/m0/weights.bin`. Set `EPSILONJAX_WEIGHTS` to use another location. The reporting script accepts `--weights`. Weights and downloaded dependencies live outside the tracked source tree.

```python
import jax
import numpy as np
from epsilonjax.batch import from_host
from epsilonjax.model import forward
from epsilonjax.weights import load

params = load('/path/to/epsilon-prism-v760')
with np.load('tests/fixtures/recorded.npz', allow_pickle=False) as fixture:
    batch = from_host(fixture, events=112, transitions=32, actions=32)
infer = jax.jit(forward, static_argnames=('bf16',))
output = infer(params, batch)
print(output.scores, output.chosen)
```

`load` accepts the policy directory, its `m0` directory, or `weights.bin`. It validates all 84 saved tensor names and shapes and the 1,939,604-parameter total. The returned nested pytree has 66 inference tensors and 1,766,610 parameters. ReadingHeads and OutcomeHeads are validated while reading the stream. The returned pytree contains the seven inference blocks. A sibling `model.json`, when present, must match the v760 architecture and schema fingerprints.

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

The script compiles the two small Java files with the unmodified release jar on the classpath and checks its SHA-256. `tools/setup_java.sh` installs a pinned Temurin JDK 21, CPU libtorch 2.11.0 and the author's DJL JNI into ignored `.cache/`. Downloads have pinned checksums. The JNI is compiled from KoutaChan/djl-rocm commit `44249bdaf5b4b223508abe49035fb1b92e9f3b4b`, the 0.40.4 version available when the jar was built. The CPU build uses `nice -n 19`, two compilation jobs and `-O1`. Linux x86-64, curl, tar, unzip, CMake and a C++ compiler are required by this bootstrap.

The exporter replays every request in `one.json` through the jar's `MjaiRoundState`. Its eight entries become eight decisions. Reach expands at its original position using the jar's riichi-discard generator. For extra gameplay, it constructs three `GameEngine` instances with wall seeds 760, 761 and 762 and four jar `HeuristicPlayer` seats each. It advances the first round of each game through `stepHanchan` and `commitDecisions`. These rounds contain 85, 70 and 61 decisions. Sampling retains new decision-kind/action-type signatures and nontrivial decisions at positions divisible by 37, producing 12 additional decisions. Four controlled MJAI cases in `tools/java/edge_requests.json` supply nine-terminals abort, concealed kan, added kan and ron contexts. The jar's `ActionGenerator` generates their complete legal lists.

Each group is captured with `ObservationWriter`, planned into a batched `HostBatch`, and filled by the original `Tokenizer`. The exporter creates `NetworkInputs`, dumps every tensor and its raw HostBatch bytes, recomputes the relation words with the original `RelationClass`, and runs `FrozenNetwork.scores` on `Device.cpu()`. Original `Prior.compute` and `Greedy.argmax` produce p0 and chosen indices. Supplemental BF16 scores and chosen indices come from the same `PrismNetwork` with its BF16 inference precision on CPU. A minimal NPY writer inside a ZIP produces standard `.npz` files. Provenance records the source commit, decision origin and legal-action strings. The release jar and the read-only input tree retain their original contents.

The schema can be inspected without loading a native engine.

```sh
.cache/jdk/bin/java -cp .cache/java:/path/to/release.jar \
  com.epsilon.prism.model.Export --schema
```

Regeneration stages complete exports under `.cache/` before installing the generated fixture files. Regenerated array contents are deterministic. ZIP timestamps can vary.

## Parity results

CPU checks on 2026-11-16 used JAX 0.12.0.1, NumPy 2.5.5 and pytest 9.2.0 under `nice -n 19`. All 19 tests passed. Four compressed fixtures occupy approximately 144 KiB and cover 24 decisions and 245 legal actions.

| Fixture | Decisions | Actions | fp32 max absolute delta s | fp32 chosen agreement |
| --- | --- | --- | --- | --- |
| `recorded.npz` | 8 | 83 | 2.42143869e-8 | 8/8 |
| `engine-00.npz` | 6 | 52 | 1.49011612e-8 | 6/6 |
| `engine-01.npz` | 6 | 49 | 1.86264515e-8 | 6/6 |
| `edges.npz` | 4 | 61 | 1.90734863e-6 | 4/4 |

The overall fp32 maximum is **1.90734863e-6**, below the required 1e-4. Chosen actions agree **24/24**. All HostBatch integer fields, transition codes, masks, recomputed relation codes and reconstructed raw bytes agree exactly. Coverage includes all eight action roles, all six gates, multi-transition calls, representative twins, empty event sequences, mixed event lengths and post-call discards. Tests additionally check jit, external-vmap-compatible single-row execution, static padding, tie-breaking, parameter totals, truncated weights and corruption in inference and training-only tensor shapes.

The supplemental bf16 CPU comparison has max absolute delta s **0.0176506042** and chosen agreement **24/24**, using a 2e-2 tolerance. The largest error occurs in the nine-terminals case, whose score is about -7.9. This is a CPU rounding check against Java's BF16 mode. The phase 1 fp32 acceptance test always uses the 1e-4 tolerance.

## Phase 2 interface

The feature implementation can produce the dense input pytree directly or first build the packed HostBatch-equivalent arrays and call `from_host`. It must reproduce the v760 categorical IDs, namespace offsets, suit canonicalization, scalar scaling and bf16 input quantization. It also supplies the seven-segment relation words, 39-key transition codes, eight DISCARD_EXACT features, ten ACTION_EXACT features, legal-action order, representative twins, bases and p0. These are observable contracts in the fixtures and the lossless adapter.

Game state needs the current round's public event history, exact per-seat safety facts and the same legal-action ordering. Feature work includes hand-shape/ukeire analysis, closed-form hit probabilities, visible-tile counts, score ladders, settlement projections and wait yaku/fu scoring. A batched scorer or a CPU callback can supply the exact features before entering this network. The committed fixtures provide integer/byte and exact-float reference inputs for that work. ShantenNumber's LGPL-3.0 and Nyanten's MIT notices must accompany the corresponding phase 2 pieces when added. Further validation needs chankan and long-event cases and broader game-state coverage.
