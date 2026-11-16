#!/usr/bin/env python3
# Exercises HostBatch.java / FrozenNetwork.java, KoutaChan/Epsilon commit 6a3698f.
# Added 2026-11-16 by EpsilonJAX contributors for fixture regeneration. GPL-3.0-only.
"""Build the tiny exporter against the original jar and stage a complete fixture set."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=Path('/var/tmp/epsilon-port'))
    parser.add_argument('--output', type=Path, default=ROOT / 'tests/fixtures')
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    args.inputs = args.inputs.resolve()
    args.output = args.output.resolve()
    if args.rounds < 0:
        parser.error('--rounds must be nonnegative')
    jar = args.inputs / 'release/epsilon-prism-1.0-SNAPSHOT-all.jar'
    expected = 'd2e67af6946631890db3b088feb48cc5bf85f0ca8d29c1f680cdb6986893a34b'
    if hashlib.sha256(jar.read_bytes()).hexdigest() != expected:
        raise ValueError('reference jar differs from the scoped v760 release')
    subprocess.run(['bash', 'tools/setup_java.sh'], cwd=ROOT, check=True)
    java = ROOT / '.cache/jdk/bin/java'
    javac = ROOT / '.cache/jdk/bin/javac'
    classes = ROOT / '.cache/java'
    classes.mkdir(exist_ok=True)
    subprocess.run(['nice', '-n', '19', str(javac), '-cp', str(jar), '-d', str(classes),
                    *map(str, sorted((ROOT / 'tools/java').glob('*.java')))], check=True)
    command = [str(java), '--enable-native-access=ALL-UNNAMED', '-Xmx2g',
               '-cp', os.pathsep.join([str(classes), str(jar)]), 'com.epsilon.prism.model.Export']
    schema = subprocess.check_output(command + ['--schema'], text=True)
    if json.loads(schema) != json.loads((ROOT / 'tools/java/schema.json').read_text()):
        raise ValueError('Java input schema differs from the frozen Python schema')
    env = os.environ.copy()
    env.update({
        'PYTORCH_LIBRARY_PATH': str(ROOT / '.cache/libtorch/lib'),
        'PYTORCH_VERSION': '2.11.0', 'PYTORCH_FLAVOR': 'cpu',
        'PYTORCH_LIBRARY_EXCLUSION': ','.join(['libnnapi_backend.so', 'libjitbackend_test.so',
            'libtorchbind_test.so', 'libbackend_with_compiler.so', 'libaoti_custom_ops.so', 'libtorch_python.so']),
        'DJL_CACHE_DIR': str(ROOT / '.cache/djl-runtime'),
        'ENGINE_CACHE_DIR': str(ROOT / '.cache/djl-runtime'),
        'LD_LIBRARY_PATH': str(ROOT / '.cache/libtorch/lib'),
        'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
    })
    with tempfile.TemporaryDirectory(prefix='fixtures-', dir=ROOT / '.cache') as staging:
        subprocess.run(['nice', '-n', '19', *command,
            str(args.inputs / 'model/epsilon-prism-v760/m0'), str(args.inputs / 'one.json'),
            staging, str(args.rounds), str(ROOT / 'tools/java/edge_requests.json')],
            cwd=ROOT / '.cache', env=env, check=True)
        args.output.mkdir(parents=True, exist_ok=True)
        generated = sorted(Path(staging).glob('*.npz'))
        generated_names = {path.name for path in generated}
        stale = [path for path in args.output.glob('engine-*.npz') if path.name not in generated_names]
        for path in generated:
            os.replace(path, args.output / path.name)
        for path in stale:
            path.unlink()


if __name__ == '__main__':
    main()
