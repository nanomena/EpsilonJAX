# Added 2026-11-16 by EpsilonJAX contributors. GPL-3.0-only.
"""Independent state-to-network parity, including the irregular scoring branches."""

from pathlib import Path
import json

import jax
import numpy as np
import pytest

from epsilonjax.state import empty_state, from_fixture, validate, history
from epsilonjax.tokenizer import tokenize
from epsilonjax.scoring import score_completed
from epsilonjax.actions import engine_action
from epsilonjax.batch import from_host
from epsilonjax.model import forward_one
from epsilonjax.schema import SCHEMA
from epsilonjax.policy import decide

FIXTURES = sorted((Path(__file__).parent / "fixtures").glob("*.npz")) + sorted(
    (Path(__file__).parent / "fixtures/state").glob("*.npz")
)
ENCODE = jax.jit(tokenize, static_argnames=("transitions",))
NETWORK = jax.jit(forward_one)
SCORE = jax.jit(score_completed)


def assert_tensors(actual, expected):
    np.testing.assert_allclose(actual["PRIOR"], expected["PRIOR"], rtol=1e-6, atol=0)
    for name, spec in SCHEMA["tensors"].items():
        a, b = np.asarray(actual[name]), expected[name]
        if name == "ROW_COLUMN":
            b = b.copy()
            b[[0, 2, 4]] = 0
        if name.endswith("_EXACT"):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=0, err_msg=name)
        else:
            np.testing.assert_array_equal(a, b, err_msg=name)
    mask = np.asarray(actual["TOKEN_MASK"])
    pair = mask[:, None] & mask[None, :]
    np.testing.assert_array_equal(
        actual["RELATION_CODES"][pair], expected["RELATION_CODES"][pair]
    )


@pytest.mark.parametrize(
    "path",
    FIXTURES,
    ids=lambda p: str(p.relative_to(Path(__file__).parent / "fixtures")),
)
def test_state_to_action_java_parity(path, params):
    with np.load(path, allow_pickle=False) as f:
        expected = from_host(f, events=128, transitions=64, actions=32)
        for row in range(len(f["ROW_COLUMN"])):
            state = validate(from_fixture(f, row))
            actual = ENCODE(state, transitions=64)
            assert_tensors(actual, {k: v[row] for k, v in expected.items()})
            result = NETWORK(params, actual)
            n = int(state["legal_count"])
            np.testing.assert_allclose(
                result.scores[:n], f["SCORES"][row, :n], atol=1e-4, rtol=0
            )
            reference = f["SCORES"][row, :n]
            gap = np.inf if n < 2 else np.sort(reference)[-1] - np.sort(reference)[-2]
            if gap >= 2e-3:
                assert int(result.chosen) == int(f["CHOSEN"][row])
            assert (
                int(engine_action(state, result.chosen))
                == state["legal"][int(result.chosen), 4]
            )


def test_ring_wrap_vmap_and_bucket_invariance():
    with np.load(FIXTURES[0]) as f:
        state = from_fixture(f, 0)
    reference = ENCODE(state, transitions=64)
    shifted = {
        **state,
        "events": np.roll(state["events"], 37, axis=0),
        "event_head": np.int32(37),
    }
    batch = jax.tree.map(lambda x, y: np.stack([x, y]), state, shifted)
    mapped = jax.jit(jax.vmap(lambda s: tokenize(s, transitions=64)))(batch)
    for name in reference:
        np.testing.assert_array_equal(mapped[name][0], mapped[name][1], err_msg=name)
    # The externally vmapped path is compared at the public exact-feature tolerance.
    for name in SCHEMA["tensors"]:
        np.testing.assert_allclose(
            mapped[name][0], reference[name], rtol=1e-6, atol=0, err_msg=name
        )
    big = ENCODE(state, transitions=192)
    for name in (
        "TRANSITION_CATEGORY",
        "TRANSITION_SCALAR",
        "TRANSITION_CODE",
        "DISCARD_EXACT",
    ):
        np.testing.assert_array_equal(big[name][:64], reference[name], err_msg=name)


def test_wait_score_java_oracle():
    samples = 0
    for path in FIXTURES:
        with np.load(path) as f:
            if "PROBE_MASK" not in f:
                continue
            for row, t, tile in np.argwhere(f["PROBE_MASK"]):
                s = from_fixture(f, row)
                h = jax.jit(history)(jax.tree.map(jax.numpy.asarray, s))
                counts = f["PROBE_COUNTS"][row, t].copy()
                counts[tile] += 1
                riichi = f["PROBE_RIICHI"][row, t]
                actual = np.asarray(
                    SCORE(
                        counts,
                        f["PROBE_MELDS"][row, t],
                        np.int32(tile),
                        h["dora"],
                        f["PROBE_RED"][row, t].astype(bool),
                        np.int32(27 + (-s["round"][2]) % 4),
                        np.int32(27 + s["round"][3] // 4),
                        np.int32(riichi),
                    )
                )[..., :3]
                expected = f["PROBE_SCORES"][row, t, tile]
                # Java only configures red when that red five is unseen, and
                # declared stance when a riichi stance exists for this transition.
                for stance in range(2 if riichi else 1):
                    for variant in range(2 if h["unseen_red"][tile] else 1):
                        np.testing.assert_array_equal(
                            actual[stance, :, variant],
                            expected[stance, :, variant],
                            err_msg=f"{path.name}/{row}/{t}/{tile}/{stance}/{variant}",
                        )
                        samples += 2
    assert samples > 100


def test_state_validation_and_rare_coverage():
    s = empty_state()
    s["legal_count"] = np.int32(1)
    s["legal"][0] = [9, -1, 0, -1, 99]
    validate(s)
    with pytest.raises(ValueError, match="capacity"):
        validate({**s, "event_count": np.int32(129)})
    with pytest.raises(ValueError, match="padding"):
        validate(
            {**s, "legal_count": np.int32(2), "legal": np.zeros((32, 5), np.int32)}
        )
    edges = Path(__file__).parent / "fixtures/state/edges.npz"
    with np.load(edges) as f:
        origins = json.loads(f["PROVENANCE"].tobytes())["decisions"]
        assert len(origins) >= 30
        assert f["STATE_event_count"].max() >= 100
        assert 2 in f["ROW_COLUMN"][:, 6]  # real CHANKAN request, not only a kan turn
        assert f["STATE_round"][:, 4].max() >= 16 and f["STATE_round"][:, 5].max() >= 16
        assert {1, 2, 3, 4, 5, 6} <= set(f["STATE_events"][:, :, 0].ravel())


def test_standalone_device_policy(params):
    with np.load(Path(__file__).parent / "fixtures/state/edges.npz") as f:
        s = from_fixture(f, 14)
        result = jax.jit(decide, static_argnames=("transitions", "bf16"))(
            params, s, transitions=64
        )
        assert int(result.chosen) == int(f["CHOSEN"][14])
        assert int(result.engine_action) == s["legal"][int(result.chosen), 4]
        n = int(s["legal_count"])
        np.testing.assert_allclose(
            result.scores[:n], f["SCORES"][14, :n], rtol=0, atol=1e-4
        )
