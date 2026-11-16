#!/usr/bin/env bash
# Build dependencies for FrozenNetwork.java, KoutaChan/Epsilon commit 6a3698f.
# Added 2026-11-16 by EpsilonJAX contributors for reproducible export. GPL-3.0-only.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .cache

fetch() {
  local target=$1 expected=$2 url=$3
  if [[ -f "$target" ]] && echo "$expected  $target" | sha256sum --check --status; then
    return
  fi
  local staging
  staging=$(mktemp "$target.XXXXXX")
  if curl -fL --retry 2 --output "$staging" "$url" && \
      echo "$expected  $staging" | sha256sum --check --status; then
    mv "$staging" "$target"
  else
    rm -f "$staging"
    return 1
  fi
}

if [[ ! -x .cache/jdk/bin/javac ]]; then
  fetch .cache/jdk.tar.gz d7f5d5cf865a2902b70ff549b97586a7d3f234e016f041ab447ea740c7d66d1c \
    'https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.13%2B9/OpenJDK21U-jdk_x64_linux_hotspot_21.0.13_9.tar.gz'
  mkdir -p .cache/jdk
  tar -xzf .cache/jdk.tar.gz -C .cache/jdk --strip-components=1
fi
if [[ ! -f .cache/libtorch/lib/libtorch.so ]]; then
  fetch .cache/libtorch.zip ee3f453f6c3e3d934339875d76a2b04d6a1731554c016fc82be1f4b8d1d4ae62 \
    'https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-2.11.0%2Bcpu.zip'
  unzip -q .cache/libtorch.zip -d .cache
fi
if [[ ! -f .cache/libtorch/lib/libdjl_torch.so ]]; then
  fetch .cache/djl.tar.gz 3ae9039d98f8a38b44a499ca21e7c4176d04f6657f4368ac9f2f88418f707bad \
    'https://codeload.github.com/KoutaChan/djl-rocm/tar.gz/44249bdaf5b4b223508abe49035fb1b92e9f3b4b'
  mkdir -p .cache/djl
  tar -xzf .cache/djl.tar.gz -C .cache/djl --strip-components=1
  export JAVA_HOME="$PWD/.cache/jdk"
  native=.cache/djl/engines/pytorch/pytorch-native
  mkdir -p "$native/build/include"
  nice -n 19 "$JAVA_HOME/bin/javac" \
    -sourcepath .cache/djl/engines/pytorch/pytorch-engine/src/main/java \
    .cache/djl/engines/pytorch/pytorch-engine/src/main/java/ai/djl/pytorch/jni/PyTorchLibrary.java \
    -h "$native/build/include" -d .cache/jni-classes
  nice -n 19 cmake -S "$native" -B .cache/native-build \
    -DCMAKE_PREFIX_PATH="$PWD/.cache/libtorch" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG'
  nice -n 19 cmake --build .cache/native-build -j 2
  cp .cache/native-build/libdjl_torch.so .cache/libtorch/lib/
fi
