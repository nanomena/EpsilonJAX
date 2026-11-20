# Epsilon-Prism 3P stage 1

Implementation targets Epsilon `c3b4683dcc6c3dee29177c9f6e57f536078446d8`,
release `epsilon-prism-3p-u3-v413`. Numerical acceptance is **pending the node
run**. No Java, javac, JAX program or pytest was run on the desktop. No generated
3P fixtures or numerical parity receipt is claimed in this tree yet.

The desktop's standard-library header walk checked all 116 saved tensors and
4,885,999 parameters, including the 18 auxiliary tensors; the inference manifest
contains 98 tensors and 4,713,134 parameters. The 19,553,244-byte weight stream
has SHA-256 `2429cd9eea9a6808728877a3afda7ef03da3767d6dc440feab23c7bfdcdb9b18`.
`python3 -m compileall -q epsilonjax tools/check_parity_3p.py tests/test_prism3p.py`
and `git diff --check` passed. This checks source syntax and stream headers,
without executing the NumPy loader or model.

## Files and interface

| File | Change |
| --- | --- |
| `epsilonjax/variants.py` | Explicit `V760` and `PRISM_3P` descriptors: metadata, counts, physical/compact tile mapping, token boundaries, capacities and head roles. No selection from inputs or weights. |
| `epsilonjax/shapes3p.py` | Complete 116-tensor shape manifest, including reading/outcome heads. |
| `epsilonjax/weights.py` | Descriptor-selected strict metadata/stream validation; omits the 18 auxiliary tensors only after checking the whole stream. Existing constants and default remain v760. |
| `epsilonjax/schema3p.py` | Independent static field packs and all 15 tensor specifications; input fingerprint `f22b982987b2d084`. The head fingerprint in the descriptor is `396d676ebb8abdb3`. |
| `epsilonjax/batch.py` | Descriptor-selected dense packing and roundtrip, local action/transition references and padding. Rejects mismatched widths and undersized buckets. |
| `epsilonjax/relations.py` | Compact 27-tile relations, modulo-3 owners, two safety columns and 1/4/31 token boundaries when 3P is selected. |
| `epsilonjax/model.py` | Three-layer v3 backbone, typed FFNs/final norms, frozen layer-0 events, attention-only candidate reread with nonlearned padding row, seventh NUKI gate, FP32/BF16 and v3 Greedy NaN ordering. |
| `tools/java/prism3p/Constructed3P.java` | Seven hand-written recorded-wall scenes, capturing 12 decisions. Unused slots fill in physical-ID order. No random games or search. |
| `tools/java/prism3p/Export3P.java` | Pinned-source CPU reference: runtime schema, all packed tensors/raw bytes, tile/relationship codes and masks, FP32/BF16 scores, p0, legal IDs, raw greedy and played twin choices, provenance. |
| `tools/java/export_3p.sh` | Single-command Linux CPU bootstrap, checksum-verified downloads and pinned production-source compilation. |
| `tools/check_parity_3p.py` | Required schema/provenance/coverage checks; exact transport/recomputed relations; both precision paths with native and padded buckets; score/choice/error report and failure exit status. |
| `tests/test_prism3p.py` | Strict loader rejection in both variant directions, corrupt inference/auxiliary weights, Java parity and transport, external single-row execution, padding, isolated NUKI composition and v3 greedy ordering. |
| `README.md`, `NOTICE` | Entry point and upstream provenance/license attribution. |

The v760 schema, tests, fixtures, Java helpers and bootstrap remain unedited.
New Java helpers are in a subdirectory so the old fixture generator's `*.java`
glob continues to select its original sources.

```python
from epsilonjax.variants import PRISM_3P
from epsilonjax.weights import load
from epsilonjax.batch import from_host
from epsilonjax.model import forward

params = load('build/prism-3p/epsilon-prism-3p-u3-v413', variant=PRISM_3P)
batch = from_host(java_npz, variant=PRISM_3P)
# Capture PRISM_3P in a jit closure, or make variant a static argument.
output = forward(params, batch, variant=PRISM_3P, bf16=False)
```

Omitting `variant` selects v760 for compatibility; it never guesses or retries
3P. There is no 3P engine-state tokenizer/adapter, GRP inference, rollout or
speed benchmark in stage 1.

## Node commands, in order

Run in a Linux x86-64 checkout of this worktree. CPU is sufficient. Requires
Python >=3.11 with venv support, bash, curl, sha256sum, tar, unzip, make,
CMake >=3.6 and a C++17 compiler. Allow about 5 GiB disk and 8 GiB RAM for the
native build. JDK 21.0.13+9 is downloaded; a system JVM is unnecessary.

```sh
cd EpsilonJAX
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
tools/java/export_3p.sh tests/fixtures/prism3p
.venv/bin/python tools/check_parity_3p.py \
  --fixtures tests/fixtures/prism3p --platform cpu \
  --report notes/prism-3p-parity.json
EPSILONJAX_3P_FIXTURES="$PWD/tests/fixtures/prism3p" \
  JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_prism3p.py
```

Then run the existing v760 suite as well, with its external v760 weights present
at the existing default path (or set `EPSILONJAX_WEIGHTS` to their actual path):

```sh
EPSILONJAX_3P_FIXTURES="$PWD/tests/fixtures/prism3p" \
  JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q
```

`--platform cuda` / `--platform rocm` allow later qualification with a suitable
JAX installation; the report records the actual backend and devices. The Java
reference remains CPU. The runner returns nonzero for absent fixtures, missing
coverage, schema drift, nonfinite values, byte/code mismatch or failed numerical
or action checks. Tests skip reference cases only when no corpus was requested
and none exists; explicitly setting `EPSILONJAX_3P_FIXTURES` makes missing files
an error. The acceptance CLI never skips.

Cold bootstrap is estimated at 15–45 minutes with two JNI compiler jobs; cached
export should take under two minutes. Parity and tests are estimated at 1–5
minutes each on CPU, including compilation. These are planning estimates,
not measured timings. Dependencies occupy roughly 3–5 GiB; allow up to 5 MiB for
small NPZ fixtures and receipts. The runner writes `notes/prism-3p-parity.json`;
review and retain it with `tests/fixtures/prism3p/` after a successful node run.
The first row is exported both alone (`empty.npz`) and in the heterogeneous
`constructed.npz`: 12 distinct decisions, 13 total exported rows.

## Downloads and provenance

`export_3p.sh` uses a separate `.cache/prism3p/` (override `PRISM3P_CACHE`) and
ignored `build/prism-3p/`; it does not alter the old v760 cache. The script's
fetch calls pin every archive's SHA-256. Source and policy archives are unpacked
from verified bytes on every run. The JAR supplies DJL/Gson dependencies and
resources, while freshly compiled pinned Epsilon classes precede it on the
runtime classpath. No Maven or GitHub package credentials are needed.

| Dependency | Download and location |
| --- | --- |
| Epsilon jar and policy | GitHub release `epsilon-prism-3p-u3-v413`, under `build/prism-3p/`. |
| Epsilon source | GitHub codeload at the full commit above; compiled from `.cache/prism3p/source/`. |
| JDK | Adoptium GitHub `temurin21-binaries`, `jdk-21.0.13+9`; `.cache/prism3p/jdk/`. |
| CPU libtorch | `https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-2.11.0%2Bcpu.zip`; `.cache/prism3p/libtorch/`. |
| DJL JNI | [djl-rocm source c06319c](https://github.com/KoutaChan/djl-rocm/tree/c06319c0d78892606daf2c2136cd73c24cf8c1dc), the 0.40.7 version; checksum `c636547ec3009f2d69c995688eb68bac00f9e404e8b2a8f2fc97112a07f0a6d7`. Built locally into `libtorch/lib/libdjl_torch.so`. |

The release JAR's `jnilib/pytorch.properties` declares
`jni_version=2.11.0-0.40.7-rocm-SNAPSHOT`. This script uses that API and builds the
matching pinned Linux CPU JNI; it never reuses v760's 0.40.4 JNI. Runtime caches
are also isolated. `dependencies.txt` records archive and native-library hashes;
each NPZ records the Epsilon commit, schema fingerprints, weights digest, Java
version and each decision's origin/legal list. The parity JSON records fixture
hashes, dependency receipt, JAX/backend, errors and choices.

## Acceptance and first-run questions

All packed integer/category/transition fields, masks, BF16 writer bytes and
recomputed tile/relation codes must match exactly. Transport of exact FP32
features is byte-exact (relative error zero, stronger than the scope's 1e-6).
This is packed-input forward qualification, not Python feature parity.

FP32 maximum absolute score error must be **<=1e-4**, with **all raw greedy and
played actions agreeing**. Cases with a top-two margin **<2e-3** are reported
separately after excluding equivalent twins; they do not relax action agreement.
BF16 starts at **2e-2**, also with choice agreement, finite values and exact zero
output padding. Its v3 bound is provisional until measured. Every check runs at
native capacities and with 96 events / 32 actions / extra transitions.

The source gives explicit equations for frozen events, typed norms/FFNs, reread
codes and NUKI composition. Remaining empirical questions are whether the pinned
snapshot JNI compiles/loads with this Linux libtorch build, the adapted recorded
walls yield the asserted legal coverage, and fused Java attention's accumulation
and BF16 rounding agree within the proposed bounds. The initial export/parity
run will settle these; a syntax-only desktop check cannot. In particular the
reread padding row, no-event branch and layer-0 event reuse have dedicated corpus
and bucket coverage. No pre-existing v760 result qualifies 3P.
