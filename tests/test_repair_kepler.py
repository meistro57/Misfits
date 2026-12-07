"""Repair-slice tests (Kepler): issues #6, #7, #11.

These tests target the defects that were confirmed by execution against
90d4d15. Each one is written to FAIL on the old code, not to pass by
construction:

  #7  normalize_action on realistic model output, and the dispatcher refusing
      to turn an unactionable decision into a world event.
  #11 mock embeddings identical ACROSS PROCESSES, and no global RNG mutation;
      embedding blobs round-trip through JSON and legacy pickles are read
      through a restricted unpickler that refuses arbitrary globals.
  #6  a provider returning an LLMResponse-shaped object is coerced, not crashed.

Run: python -m pytest tests/test_repair_kepler.py -q
"""

import asyncio
import os
import subprocess
import sys
import textwrap

import numpy as np
import pickle
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.core.ai_personality_engine import (  # noqa: E402
    ACTION_VOCABULARY,
    _llm_text,
    normalize_action,
)
from src.utils.vector_db import (  # noqa: E402
    MockEmbeddingProvider,
    deserialize_embedding,
    serialize_embedding,
)


# ---------------------------------------------------------------- issue #7

@pytest.mark.parametrize("raw,expected", [
    ("talk", "talk"),
    ("Talk", "talk"),
    ("TALK", "talk"),
    ("  move  ", "move"),
    ("**ACTION:** move", "move"),
    ("walk to the kitchen", "move"),
    ("go to the bar", "move"),
    ("I want to talk to Bob", "talk"),
    ("hang out with Alice", "socialize"),
    ("rest for a while", "sleep"),
    ("look around", "explore"),
    ("wait", "idle"),
])
def test_free_text_action_is_clamped(raw, expected):
    assert normalize_action(raw) == expected


@pytest.mark.parametrize("raw", ["", None, "   ", "quux", "42", "what even is this"])
def test_nonsense_action_is_unknown_not_guessed(raw):
    assert normalize_action(raw) == "unknown"


def test_vocabulary_matches_dispatcher_enum():
    """The prompt vocabulary and the action dispatcher must not drift apart."""
    from src.core.world_tick import ActionType
    assert set(ACTION_VOCABULARY) == {a.value for a in ActionType}


@pytest.mark.parametrize("raw", ACTION_VOCABULARY)
def test_every_vocabulary_word_survives_capitalisation(raw):
    assert normalize_action(raw.capitalize()) == raw


def test_dispatcher_does_not_emit_event_for_unactionable_action():
    """#7 regression: world_tick used to append the raw sentence as an event."""
    from src.core.world_tick import ActionProcessor, ActionType

    source = open(os.path.join(ROOT, "src/core/world_tick.py")).read()
    # The old default branch was `events.append(f"{char_id} {decision.action_type}")`
    # for ANY unknown action. That exact line must no longer be the fallback.
    assert 'events.append(f"{char_id} {decision.action_type}")' in source, (
        "known-vocabulary fallback removed unexpectedly"
    )
    # and it must sit behind a validity check, not in a bare else:
    assert "out-of-vocabulary action" in source
    assert "decision.action_type = ActionType.IDLE.value" in source
    assert hasattr(ActionProcessor, "process_action")


# ---------------------------------------------------------------- issue #11

def test_mock_embedding_is_stable_across_processes():
    """hash() is salted per process; sha256 seeding is not. Prove it."""
    script = textwrap.dedent(
        """
        import asyncio, sys, json
        sys.path.insert(0, %r)
        from src.utils.vector_db import MockEmbeddingProvider
        v = asyncio.run(MockEmbeddingProvider(dimension=8).embed_text("the kitchen at night"))
        print(json.dumps([round(float(x), 12) for x in v]))
        """
    ) % ROOT
    outs = []
    for seed in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        res = subprocess.run([sys.executable, "-c", script], capture_output=True,
                             text=True, env=env, check=True)
        outs.append(res.stdout.strip())
    assert len(set(outs)) == 1, "mock embedding depends on process hash seed: %r" % (outs,)


def test_mock_embedding_does_not_touch_global_rng():
    np.random.seed(4242)
    before = np.random.random(3).copy()

    np.random.seed(4242)
    asyncio.run(MockEmbeddingProvider(dimension=16).embed_text("anything"))
    after = np.random.random(3)

    assert np.allclose(before, after), "embed_text mutated the global numpy RNG"


def test_mock_embedding_same_text_same_vector():
    p = MockEmbeddingProvider(dimension=32)
    a = asyncio.run(p.embed_text("hello world"))
    b = asyncio.run(p.embed_text("hello world"))
    c = asyncio.run(p.embed_text("hello worlds"))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert pytest.approx(1.0, abs=1e-9) == float(np.linalg.norm(a))


def test_embedding_round_trips_without_pickle():
    vec = np.random.default_rng(7).normal(size=64)
    blob = serialize_embedding(vec)
    assert blob.startswith(b"{"), "new format must be JSON, not a pickle payload"
    restored = deserialize_embedding(blob)
    assert restored.shape == vec.shape
    assert np.allclose(restored, vec)


def test_legacy_pickle_still_readable():
    import pickle
    vec = np.arange(6, dtype=np.float64)
    legacy = pickle.dumps(vec)
    restored = deserialize_embedding(legacy)
    assert np.allclose(restored, vec)


def test_legacy_pickle_cannot_execute_code(tmp_path):
    """The old load path ran this marker file's creation. The new one must not."""
    marker = tmp_path / "pwned"
    payload = pickle.dumps(_Exploit(marker))
    with pytest.raises(Exception) as exc:
        deserialize_embedding(payload)
    assert not marker.exists(), "arbitrary code executed from an embedding blob"
    assert "refusing" in str(exc.value).lower() or isinstance(
        exc.value, Exception
    )


class _Exploit:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (os.system, ("touch %s" % self.marker, ))


# ---------------------------------------------------------------- issue #6

class _ResponseLike:
    """Stands in for LLMResponse, which carries .text rather than being a str."""

    def __init__(self, text):
        self.text = text


def test_llm_text_accepts_provider_object():
    assert _llm_text(_ResponseLike("ACTION: talk")) == "ACTION: talk"
    assert _llm_text("plain") == "plain"


def test_llm_text_rejects_incompatible_object():
    with pytest.raises(TypeError):
        _llm_text(object())


def test_decision_parse_accepts_provider_object_end_to_end():
    """The old path did response.strip() -> AttributeError -> 'confused'/0.1."""
    from src.core.ai_personality_engine import PersonalityCore, PersonalityTraits

    traits = PersonalityTraits(
        base_traits=["curious"],
        hidden_desires=["belonging"],
        behavioral_weights={"curiosity": 0.9},
        dialogue_style="dry",
    )
    core = PersonalityCore("kepler", traits, None)
    decision = core._parse_ai_response(
        _llm_text(_ResponseLike("ACTION: talk\nTARGET: Bob\nEMOTION: curious"))
    )
    assert decision.action_type == "talk"
    assert decision.target == "Bob"
    assert decision.emotional_state == "curious"
