#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Linux x86-64 CPU bootstrap, independent of the v760 .cache/java setup.
# Requirements: bash, curl, sha256sum, tar, unzip, CMake >=3.6, C++17 compiler,
# make, ~5 GB free disk and ~4 GB RAM (JNI build with two jobs).
# Downloads: Temurin JDK 21.0.13+9 (Adoptium GitHub), CPU libtorch 2.11.0
# (download.pytorch.org), DJL 0.40.7-rocm-SNAPSHOT source c06319c (GitHub codeload),
# pinned Epsilon release jar/policy (GitHub releases) and source (codeload).
# Everything is SHA-256 checked; no Maven credentials or GPU required.
# Cache: .cache/prism3p (override PRISM3P_CACHE); release data: build/prism-3p.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || ( $# == 2 && $2 != --state ) ]]; then
  echo 'usage: tools/java/export_3p.sh OUT_DIR [--state]' >&2; exit 2
fi
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
cd "$root"
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || { echo 'Linux x86-64 required' >&2; exit 2; }
cache=${PRISM3P_CACHE:-$root/.cache/prism3p}
assets=$root/build/prism-3p
mkdir -p "$cache" "$assets"
cache=$(cd "$cache" && pwd)
fetch() {
  local target=$1 expected=$2 url=$3 staging
  if [[ -f $target ]] && echo "$expected  $target" | sha256sum --check --status; then return; fi
  staging=$(mktemp "$target.XXXXXX")
  if curl -fL --retry 3 --output "$staging" "$url" && echo "$expected  $staging" | sha256sum --check --status; then
    mv "$staging" "$target"
  else
    rm -f "$staging"
    echo "download or checksum failed: $url" >&2; exit 1
  fi
}
commit=c3b4683dcc6c3dee29177c9f6e57f536078446d8
djl_commit=c06319c0d78892606daf2c2136cd73c24cf8c1dc
release=https://github.com/KoutaChan/Epsilon/releases/download/epsilon-prism-3p-u3-v413
jar=$assets/epsilon-prism-3p-1.0-SNAPSHOT-all.jar
fetch "$jar" 68d0ea67f380e57c6cb4b8c0e77362862a11ad4031a84d19c00c04fc537c0717 "$release/epsilon-prism-3p-1.0-SNAPSHOT-all.jar"
fetch "$assets/source-c3b4683.tar.gz" f1d4e3cd2c0ebc3dcd6113c07909308cb3bb3dfd24bae3150381662d8e4a0632 "https://codeload.github.com/KoutaChan/Epsilon/tar.gz/$commit"
fetch "$assets/epsilon-prism-3p-u3-v413.zip" 63094459e10727f0d214e89a298462bc5bc4eda01610d59d6bdf915f09a95952 "$release/epsilon-prism-3p-u3-v413.zip"
# Always unpack the verified archives so stale local source/weights cannot enter a receipt.
mkdir -p "$cache/source"
tar -xzf "$assets/source-c3b4683.tar.gz" -C "$cache/source" --strip-components=1
unzip -qo "$assets/epsilon-prism-3p-u3-v413.zip" -d "$assets"
model=$assets/epsilon-prism-3p-u3-v413/m0
echo "2429cd9eea9a6808728877a3afda7ef03da3767d6dc440feab23c7bfdcdb9b18  $model/weights.bin" | sha256sum --check
fetch "$cache/jdk.tar.gz" d7f5d5cf865a2902b70ff549b97586a7d3f234e016f041ab447ea740c7d66d1c \
  'https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.13%2B9/OpenJDK21U-jdk_x64_linux_hotspot_21.0.13_9.tar.gz'
if [[ ! -x $cache/jdk/bin/javac ]]; then
  mkdir -p "$cache/jdk"
  tar -xzf "$cache/jdk.tar.gz" -C "$cache/jdk" --strip-components=1
fi
export JAVA_HOME=$cache/jdk
fetch "$cache/libtorch.zip" ee3f453f6c3e3d934339875d76a2b04d6a1731554c016fc82be1f4b8d1d4ae62 \
  'https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-2.11.0%2Bcpu.zip'
if [[ ! -f $cache/libtorch/lib/libtorch.so ]]; then unzip -q "$cache/libtorch.zip" -d "$cache"; fi
fetch "$cache/djl.tar.gz" c636547ec3009f2d69c995688eb68bac00f9e404e8b2a8f2fc97112a07f0a6d7 \
  "https://codeload.github.com/KoutaChan/djl-rocm/tar.gz/$djl_commit"
if [[ ! -f $cache/libtorch/lib/libdjl_torch.so ]]; then
  mkdir -p "$cache/djl"
  tar -xzf "$cache/djl.tar.gz" -C "$cache/djl" --strip-components=1
  native=$cache/djl/engines/pytorch/pytorch-native
  mkdir -p "$native/build/include"
  "$JAVA_HOME/bin/javac" -cp "$jar" \
    -sourcepath "$cache/djl/engines/pytorch/pytorch-engine/src/main/java" \
    "$cache/djl/engines/pytorch/pytorch-engine/src/main/java/ai/djl/pytorch/jni/PyTorchLibrary.java" \
    -h "$native/build/include" -d "$cache/jni-classes"
  nice -n 19 cmake -S "$native" -B "$cache/native-build" \
    -DCMAKE_PREFIX_PATH="$cache/libtorch" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG'
  nice -n 19 cmake --build "$cache/native-build" -j 2
  cp "$cache/native-build/libdjl_torch.so" "$cache/libtorch/lib/"
fi
mkdir -p "$cache/classes"
# Compile the pinned production source against the release's bundled DJL/Gson APIs.
# classes precede the jar at runtime; the reference cannot silently use an old model.
source_dirs=()
for module in epsilon-mahjong epsilon-agent epsilon-classic epsilon-grp epsilon-prism-hip epsilon-prism epsilon-prism-3p; do
  source_dirs+=("$cache/source/$module/src/main/java")
done
mapfile -d '' source_files < <(find "${source_dirs[@]}" -name '*.java' -print0)
"$JAVA_HOME/bin/javac" --release 21 -cp "$jar" -d "$cache/classes" \
  "${source_files[@]}" tools/java/prism3p/*.java
export PYTORCH_LIBRARY_PATH=$cache/libtorch/lib
export PYTORCH_VERSION=2.11.0
export PYTORCH_FLAVOR=cpu
export PYTORCH_LIBRARY_EXCLUSION=libnnapi_backend.so,libjitbackend_test.so,libtorchbind_test.so,libbackend_with_compiler.so,libaoti_custom_ops.so,libtorch_python.so
export LD_LIBRARY_PATH=$cache/libtorch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export DJL_CACHE_DIR=$cache/runtime
export ENGINE_CACHE_DIR=$cache/runtime
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
exporter=com.epsilon.prism.model.Export3P
if [[ ${2:-} == --state ]]; then exporter=com.epsilon.prism.model.ExportState3P; fi
export_status=0
"$JAVA_HOME/bin/java" --enable-native-access=ALL-UNNAMED -Xmx2g -cp "$cache/classes:$jar" "$exporter" "$model" "$out" || export_status=$?
# External dependency receipt accompanies the per-fixture Java provenance.
{
  echo "epsilon_source=$commit"
  echo "djl_source=$djl_commit"
  echo 'djl_version=0.40.7-rocm-SNAPSHOT'
  echo 'libtorch=2.11.0+cpu'
  sha256sum "$jar" "$assets/source-c3b4683.tar.gz" "$model/weights.bin" "$cache/djl.tar.gz" "$cache/libtorch.zip" "$cache/jdk.tar.gz" "$cache/libtorch/lib/libdjl_torch.so"
} > "$out/dependencies.txt"
if [[ $export_status == 0 ]]; then
  echo "Reference fixtures ready: $out"
else
  echo "Export returned $export_status; available fixtures and diagnostics: $out" >&2
fi
exit "$export_status"
