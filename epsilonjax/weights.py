# Ports PrismNetwork.java and the DJL saveParameters format, Epsilon commit 6a3698f.
# Modified 2026-11-16 by EpsilonJAX contributors for NumPy loading. GPL-3.0-only.
"""Strict DJL parameter streams, selected by explicit release descriptor."""

from pathlib import Path
import json
import struct

import numpy as np

from .variants import V760, PRISM_3P, require_variant
from .shapes3p import SHAPES_3P

TOTAL_PARAMETERS = 1_939_604
INFERENCE_PARAMETERS = 1_766_610
CHILDREN = (
    "stateEmbedding", "encoder0", "encoder1", "finalNorm", "candidate",
    "discardValue", "gates", "reading", "outcome",
)

# Every saved tensor, including the validated training-only heads.
SHAPES = {
    'stateEmbedding.tableG': (149, 16),
    'stateEmbedding.projectG': (256, 187),
    'stateEmbedding.projectGBias': (256,),
    'stateEmbedding.tableP': (238, 16),
    'stateEmbedding.projectP': (256, 248),
    'stateEmbedding.projectPBias': (256,),
    'stateEmbedding.tableT': (91, 8),
    'stateEmbedding.projectT': (256, 102),
    'stateEmbedding.projectTBias': (256,),
    'stateEmbedding.tableE': (193, 8),
    'stateEmbedding.projectE': (256, 69),
    'stateEmbedding.projectEBias': (256,),
    'encoder0.attentionNorm': (256,),
    'encoder0.qkv': (384, 256),
    'encoder0.qkvBias': (384,),
    'encoder0.relation': (112, 8),
    'encoder0.output': (256, 128),
    'encoder0.outputBias': (256,),
    'encoder0.ffnNorm': (256,),
    'encoder0.up': (512, 256),
    'encoder0.upBias': (512,),
    'encoder0.down': (256, 512),
    'encoder0.downBias': (256,),
    'encoder1.attentionNorm': (256,),
    'encoder1.qkv': (384, 256),
    'encoder1.qkvBias': (384,),
    'encoder1.relation': (112, 8),
    'encoder1.output': (256, 128),
    'encoder1.outputBias': (256,),
    'encoder1.ffnNorm': (256,),
    'encoder1.up': (512, 256),
    'encoder1.upBias': (512,),
    'encoder1.down': (256, 512),
    'encoder1.downBias': (256,),
    'finalNorm.gain': (256,),
    'candidate.table': (255, 8),
    'candidate.project': (256, 144),
    'candidate.projectBias': (256,),
    'candidate.tileEntry': (256, 256),
    'candidate.queryNorm': (256,),
    'candidate.query': (128, 256),
    'candidate.queryBias': (128,),
    'candidate.keyValue': (256, 256),
    'candidate.keyValueBias': (256,),
    'candidate.codeKey': (109, 128),
    'candidate.codeValue': (109, 128),
    'candidate.output': (256, 128),
    'candidate.outputBias': (256,),
    'candidate.ffnNorm': (256,),
    'candidate.up': (512, 256),
    'candidate.upBias': (512,),
    'candidate.down': (256, 512),
    'candidate.downBias': (256,),
    'discardValue.norm': (256,),
    'discardValue.hidden': (256, 256),
    'discardValue.hiddenBias': (256,),
    'discardValue.output': (256,),
    'discardValue.exact': (8,),
    'gates.norm': (256,),
    'gates.hidden': (256, 768),
    'gates.hiddenBias': (256,),
    'gates.kindOffset': (6, 256),
    'gates.exactProjection': (6, 256, 10),
    'gates.output': (6, 256),
    'gates.outputBias': (6,),
    'gates.exactOutput': (6, 10),
    'reading.tenpai': (1, 256),
    'reading.tenpaiBias': (1,),
    'reading.shanten': (4, 256),
    'reading.shantenBias': (4,),
    'reading.dangerSeat': (64, 256),
    'reading.dangerTile': (64, 256),
    'reading.dangerBias': (1,),
    'reading.waitsSeat': (64, 256),
    'reading.waitsTile': (64, 256),
    'reading.waitsBias': (1,),
    'reading.dangerPointsSeat': (64, 256),
    'reading.dangerPointsTile': (64, 256),
    'reading.dangerPointsBias': (1,),
    'outcome.norm': (256,),
    'outcome.hidden': (128, 512),
    'outcome.hiddenBias': (128,),
    'outcome.output': (58, 128),
    'outcome.outputBias': (58,),
}


def load(path, *, variant=V760):
    """Return nested ``{block: {name: np.float32 array}}`` inference parameters.

    Accept weights.bin, its m0 directory, or a policy directory.
    The default is always V760; use variant=PRISM_3P for v413. No auto-detection.
    Validate the entire stream, then discard ReadingHeads and OutcomeHeads.
    """
    variant = require_variant(variant)
    shapes = SHAPES if variant is V760 else SHAPES_3P
    children = variant.children
    path = Path(path)
    if path.is_dir():
        path = path / ("weights.bin" if (path / "weights.bin").exists() else "m0/weights.bin")
    metadata = path.with_name("model.json")
    if metadata.exists():
        expected = variant.metadata
        actual = json.loads(metadata.read_text())
        if any(actual.get(k) != v for k, v in expected.items()):
            raise ValueError("model.json does not describe Prism " + variant.name)
    data = path.read_bytes()
    position = 0

    def take(fmt):
        nonlocal position
        size = struct.calcsize(fmt)
        if position + size > len(data):
            raise ValueError("truncated DJL parameter stream")
        values = struct.unpack_from(fmt, data, position)
        position += size
        return values

    def utf():
        nonlocal position
        length, = take(">H")
        if position + length > len(data):
            raise ValueError("truncated DJL string")
        value = data[position:position + length].decode("ascii")
        position += length
        return value

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    tensors = {}
    block = -1
    while position < len(data):
        if data[position] == 1:
            version, count = take(">Bi")
            require(version == 1 and count == 0, "unsupported DJL block header")
            block += 1
            require(block <= len(children), "too many DJL blocks")
            continue
        magic, version = take(">HB")
        require(magic == ord("P") and version == 1, "unsupported DJL parameter")
        require(1 <= block <= len(children), "parameter outside a child block")
        name = children[block - 1] + "." + utf()
        require(name in shapes and name not in tensors, "unknown or duplicate tensor " + name)
        require(utf() == "NDAR", "missing NDAR marker")
        version, named = take(">iB")
        require(version == 3 and named in (0, 1), "unsupported NDAR version")
        if named:
            utf()
        require(utf() == "DENSE" and utf() == "FLOAT32", "expected dense fp32 weights")
        rank, = take(">i")
        require(rank == len(shapes[name]), "wrong rank for " + name)
        shape = take(">" + "q" * rank)
        require(shape == shapes[name], "wrong shape for " + name)
        layouts, = take(">i")
        require(layouts in (0, rank), "invalid tensor layout")
        take(">" + "H" * layouts)
        order, size = take(">Bi")
        require(order == ord("<") and size == 4 * int(np.prod(shape)), "invalid tensor byte size")
        require(position + size <= len(data), "truncated tensor " + name)
        tensors[name] = np.frombuffer(data, dtype="<f4", count=size // 4, offset=position).reshape(shape).copy()
        position += size
    require(block == len(children) and tensors.keys() == shapes.keys(), "incomplete DJL stream")
    require(len(tensors) == variant.tensors, "wrong tensor count")
    require(sum(a.size for a in tensors.values()) == variant.parameters, "wrong total parameter count")
    params = {child: {} for child in children[:-2]}
    for name, value in tensors.items():
        child, parameter = name.split(".")
        if child in params:
            params[child][parameter] = value
    require(sum(len(p) for p in params.values()) == variant.inference_tensors, "wrong inference tensor count")
    require(sum(a.size for p in params.values() for a in p.values()) == variant.inference_parameters,
            "wrong inference parameter count")
    return params
