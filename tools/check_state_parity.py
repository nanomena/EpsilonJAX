#!/usr/bin/env python3
# Added 2026-11-16 by EpsilonJAX contributors. GPL-3.0-only.
"""Regenerated state -> JAX tensors -> JAX network vs independent Java reference."""

import argparse
import json
import os
from pathlib import Path
import sys

os.environ["JAX_PLATFORMS"] = "cpu"
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
if hasattr(os, "nice"):
    os.nice(max(0, 19 - os.getpriority(os.PRIO_PROCESS, 0)))

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epsilonjax.batch import from_host
from epsilonjax.model import forward_one
from epsilonjax.schema import SCHEMA
from epsilonjax.state import from_fixture, validate
from epsilonjax.tokenizer import tokenize
from epsilonjax.weights import load

CLASSES = ["TURN", "RESPONSE", "CHANKAN", "POST_CALL_DAHAI"]


def compare(actual, expected):
    """Return per-tensor statistics; packed row offsets are normalized to zero."""
    result = {}
    for name, spec in SCHEMA["tensors"].items():
        a, b = np.asarray(actual[name]), np.asarray(expected[name])
        if name == "ROW_COLUMN":
            b = b.copy()
            b[[0, 2, 4]] = 0
        same = a == b
        diff = np.abs(a.astype(np.float64) - b)
        relative = diff / np.maximum(np.abs(b), 1e-30)
        result[name] = {
            "elements": int(a.size),
            "equal": int(same.sum()),
            "max_abs": float(diff.max(initial=0)),
            "max_rel": float(relative.max(initial=0)),
        }
    mask = np.asarray(actual["TOKEN_MASK"])
    pair = mask[:, None] & mask[None, :]
    a, b = (
        np.asarray(actual["RELATION_CODES"])[pair],
        np.asarray(expected["RELATION_CODES"])[pair],
    )
    result["RELATION_CODES"] = {
        "elements": int(a.size),
        "equal": int(np.sum(a == b)),
        "max_abs": float(np.max(np.abs(a.astype(float) - b), initial=0)),
        "max_rel": 0.0,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=Path("tests/fixtures"))
    parser.add_argument("--additional-fixtures", type=Path, action="append", default=[])
    parser.add_argument(
        "--weights",
        default=os.environ.get(
            "EPSILONJAX_WEIGHTS", "/var/tmp/epsilon-port/model/epsilon-prism-v760"
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--transitions", type=int, default=192)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    params = load(args.weights)
    encode = jax.jit(tokenize, static_argnames=("transitions",))
    network = jax.jit(forward_one)
    report = {
        "backend": jax.default_backend(),
        "decisions": 0,
        "strata": {},
        "tensors": {},
        "failures": [],
        "coverage": {},
    }
    seen = set()
    paths = [
        path
        for directory in [args.fixtures, *args.additional_fixtures]
        for path in sorted(directory.glob("*.npz"))
    ]
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            expected = from_host(
                f, events=128, transitions=args.transitions, actions=32
            )
            origins = json.loads(f["PROVENANCE"].tobytes())["decisions"]
            for row in range(len(f["ROW_COLUMN"])):
                origin = origins[row]["origin"]
                if origin in seen:
                    continue
                seen.add(origin)
                if args.limit is not None and report["decisions"] >= args.limit:
                    break
                s = validate(from_fixture(f, row))
                actual = encode(s, transitions=args.transitions)
                reference = {k: v[row] for k, v in expected.items()}
                stats = compare(actual, reference)
                kind = CLASSES[int(s["round"][0])]
                stratum = report["strata"].setdefault(
                    kind,
                    dict(
                        decisions=0,
                        integer_elements=0,
                        integer_equal=0,
                        exact_elements=0,
                        exact_equal=0,
                        max_exact_abs=0.0,
                        max_exact_rel=0.0,
                        max_score_abs=0.0,
                        argmax_equal=0,
                        near_ties=0,
                        near_tie_disagreements=0,
                        other_disagreements=0,
                    ),
                )
                stratum["decisions"] += 1
                for name, stat in stats.items():
                    aggregate = report["tensors"].setdefault(
                        name, dict(elements=0, equal=0, max_abs=0.0, max_rel=0.0)
                    )
                    aggregate["elements"] += stat["elements"]
                    aggregate["equal"] += stat["equal"]
                    aggregate["max_abs"] = max(aggregate["max_abs"], stat["max_abs"])
                    aggregate["max_rel"] = max(aggregate["max_rel"], stat["max_rel"])
                    exact = name.endswith("_EXACT")
                    integer = name.endswith("_CATEGORY") or name in (
                        "ACTION_COLUMN",
                        "ROW_COLUMN",
                        "TRANSITION_CODE",
                        "RELATION",
                        "RELATION_CODES",
                    )
                    if integer:
                        stratum["integer_elements"] += stat["elements"]
                        stratum["integer_equal"] += stat["equal"]
                    if exact:
                        stratum["exact_elements"] += stat["elements"]
                        stratum["exact_equal"] += stat["equal"]
                        stratum["max_exact_abs"] = max(
                            stratum["max_exact_abs"], stat["max_abs"]
                        )
                        stratum["max_exact_rel"] = max(
                            stratum["max_exact_rel"], stat["max_rel"]
                        )
                    bad = (
                        (integer and stat["elements"] != stat["equal"])
                        or (exact and stat["max_rel"] > 1e-6)
                        or (
                            name.endswith("_SCALAR")
                            and stat["elements"] != stat["equal"]
                        )
                    )
                    if bad and len(report["failures"]) < 60:
                        a, b = np.asarray(actual[name]), np.asarray(reference[name])
                        indices = np.argwhere(a != b)
                        report["failures"].append(
                            dict(
                                file=path.name,
                                row=row,
                                tensor=name,
                                stats=stat,
                                examples=[
                                    dict(
                                        index=i.tolist(),
                                        actual=float(a[tuple(i)]),
                                        java=float(b[tuple(i)]),
                                    )
                                    for i in indices[:4]
                                ],
                            )
                        )
                prediction = network(params, actual)
                n = int(s["legal_count"])
                ref = f["SCORES"][row, :n]
                score_error = float(
                    np.max(np.abs(np.asarray(prediction.scores)[:n] - ref))
                )
                stratum["max_score_abs"] = max(stratum["max_score_abs"], score_error)
                equal = int(prediction.chosen) == int(f["CHOSEN"][row])
                gap = np.inf if n < 2 else float(np.sort(ref)[-1] - np.sort(ref)[-2])
                near = gap < 2e-3
                stratum["near_ties"] += int(near)
                stratum["argmax_equal"] += int(equal)
                stratum["near_tie_disagreements"] += int(near and not equal)
                stratum["other_disagreements"] += int(not near and not equal)
                if not equal and not near and len(report["failures"]) < 60:
                    report["failures"].append(
                        dict(
                            file=path.name,
                            row=row,
                            choice=int(prediction.chosen),
                            java=int(f["CHOSEN"][row]),
                            gap=gap,
                        )
                    )
                report["decisions"] += 1
                cov = report["coverage"]
                cov["max_events"] = max(cov.get("max_events", 0), int(s["event_count"]))
                cov["max_transitions"] = max(
                    cov.get("max_transitions", 0), int(actual["ROW_COLUMN"][5])
                )
                cov["max_honba"] = max(cov.get("max_honba", 0), int(s["round"][4]))
                cov["max_kyotaku"] = max(cov.get("max_kyotaku", 0), int(s["round"][5]))
                if np.any(s["round"][3] >= 7):
                    cov["late_round"] = cov.get("late_round", 0) + 1
                for action_kind in set(s["legal"][:n, 0].tolist()):
                    key = f"action_{action_kind}"
                    cov[key] = cov.get(key, 0) + 1
            print(
                f"{path.name}: {report['decisions']} decisions, {len(report['failures'])} failures",
                file=sys.stderr,
                flush=True,
            )
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("tensors", "failures")},
            indent=2,
        )
    )
    if report["failures"]:
        print(json.dumps(report["failures"][:10], indent=2), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
