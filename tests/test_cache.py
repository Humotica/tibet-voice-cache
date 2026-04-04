"""Tests for tibet-voice-cache core functionality."""

import json
import tempfile
from pathlib import Path

from tibet_voice_cache import VoiceCache
from tibet_voice_cache.summary import SummaryBuilder, SummaryStyle


# ── Core cache ───────────────────────────────────────────────────────

def test_basic_add_and_retrieve():
    cache = VoiceCache(actor="test_user")
    cache.add_user("Hello!")
    cache.add_ai("Hi there!")

    assert cache.user_said == ["Hello!"]
    assert cache.ai_said == ["Hi there!"]
    assert len(cache) == 2
    assert not cache.is_empty


def test_empty_cache():
    cache = VoiceCache(actor="empty")
    assert cache.is_empty
    assert len(cache) == 0
    assert cache.build_context() == ""


def test_max_turns_trimming():
    cache = VoiceCache(actor="trim_test", max_turns=3)
    for i in range(10):
        cache.add_user(f"msg {i}")
    assert len(cache.user_said) == 3
    assert cache.user_said == ["msg 7", "msg 8", "msg 9"]


def test_whitespace_handling():
    cache = VoiceCache(actor="ws")
    cache.add_user("  ")
    cache.add_user("  hello  ")
    assert cache.user_said == ["hello"]


def test_turn_counter():
    cache = VoiceCache(actor="turns")
    cache.add_user("q1")
    cache.add_ai("a1")
    cache.complete_turn()
    cache.add_user("q2")
    cache.add_ai("a2")
    cache.complete_turn()
    assert cache.turn_count == 2


def test_session_transcripts_bulk():
    cache = VoiceCache(actor="bulk")
    cache.add_session_transcripts(
        user_texts=["hello", "how are you", ""],
        ai_texts=["hi!", "I'm good"],
    )
    assert cache.user_said == ["hello", "how are you"]
    assert cache.ai_said == ["hi!", "I'm good"]


def test_clear():
    cache = VoiceCache(actor="clear_test")
    cache.add_user("test")
    cache.add_ai("response")
    cache.clear()
    assert cache.is_empty
    assert cache.turn_count == 0


def test_repr():
    cache = VoiceCache(actor="repr_test")
    cache.add_user("a")
    cache.add_ai("b")
    assert "repr_test" in repr(cache)
    assert "user=1" in repr(cache)
    assert "ai=1" in repr(cache)


# ── Persistence ──────────────────────────────────────────────────────

def test_persistence_save_and_load():
    with tempfile.TemporaryDirectory() as tmp:
        # Save
        cache1 = VoiceCache(actor="persist", storage_dir=tmp)
        cache1.add_user("Remember this")
        cache1.add_ai("I will!")

        # Load in new instance
        cache2 = VoiceCache(actor="persist", storage_dir=tmp)
        assert cache2.user_said == ["Remember this"]
        assert cache2.ai_said == ["I will!"]


def test_persistence_file_format():
    with tempfile.TemporaryDirectory() as tmp:
        cache = VoiceCache(actor="format_test", storage_dir=tmp)
        cache.add_user("hello")
        cache.add_ai("hi")

        path = Path(tmp) / "format_test.json"
        assert path.exists()

        data = json.loads(path.read_text())
        assert "user_said" in data
        assert "ai_said" in data
        assert "updated" in data
        assert data["actor"] == "format_test"


def test_safe_key_special_chars():
    with tempfile.TemporaryDirectory() as tmp:
        cache = VoiceCache(actor="user@device:123/session", storage_dir=tmp)
        cache.add_user("test")

        path = Path(tmp) / "user_device_123_session.json"
        assert path.exists()


# ── Migration ────────────────────────────────────────────────────────

def test_from_mixed_history():
    legacy = [
        {"role": "user", "content": "What time is it?"},
        {"role": "assistant", "content": "It's 3pm!"},
        {"role": "user", "content": "Thanks"},
        {"role": "assistant", "content": "You're welcome"},
    ]
    cache = VoiceCache.from_mixed_history(legacy, actor="migrated")
    assert cache.user_said == ["What time is it?", "Thanks"]
    assert cache.ai_said == ["It's 3pm!", "You're welcome"]


def test_from_mixed_history_skips_empty():
    legacy = [
        {"role": "user", "content": ""},
        {"role": "assistant", "content": "(no response)"},
        {"role": "user", "content": "Real question"},
        {"role": "assistant", "content": "Real answer"},
    ]
    cache = VoiceCache.from_mixed_history(legacy, actor="migrated")
    assert cache.user_said == ["Real question"]
    assert cache.ai_said == ["(no response)", "Real answer"]


# ── Summary builder ──────────────────────────────────────────────────

def test_labeled_summary():
    builder = SummaryBuilder(style=SummaryStyle.LABELED)
    result = builder.build(["Hello"], ["Hi!"])
    assert "PRIOR CONTEXT" in result
    assert "The user previously said:" in result
    assert "Hello" in result
    assert "Hi!" in result
    assert "Do NOT respond" in result


def test_labeled_summary_nl():
    builder = SummaryBuilder(style=SummaryStyle.LABELED, language="nl")
    result = builder.build(["Hallo"], ["Hoi!"])
    assert "EERDER BESPROKEN" in result
    assert "De gebruiker zei eerder:" in result


def test_compact_summary():
    builder = SummaryBuilder(style=SummaryStyle.COMPACT)
    result = builder.build(["weather?"], ["sunny!"])
    assert "[Context]" in result
    assert "weather?" in result
    assert "sunny!" in result


def test_narrative_summary():
    builder = SummaryBuilder(style=SummaryStyle.NARRATIVE)
    result = builder.build(["Hello"], ["Hi!"])
    assert "Earlier in the conversation:" in result
    assert 'The user said: "Hello"' in result


def test_chronological_summary():
    builder = SummaryBuilder(style=SummaryStyle.CHRONOLOGICAL)
    result = builder.build(["q1", "q2"], ["a1", "a2"])
    assert "Previously discussed:" in result
    assert "1." in result
    assert "2." in result


def test_truncation():
    builder = SummaryBuilder(max_chars_per_item=10)
    result = builder.build(["This is a very long message that exceeds the limit"], [])
    assert "..." in result


def test_empty_summary():
    builder = SummaryBuilder()
    assert builder.build([], []) == ""


def test_no_replay_disabled():
    builder = SummaryBuilder(no_replay_instruction=False)
    result = builder.build(["Hello"], ["Hi"])
    assert "Do NOT respond" not in result


def test_custom_language():
    custom = {
        "header": "--- BEFORE ---",
        "footer": "--- END ---",
        "user_label": "Human said:",
        "ai_label": "Bot said:",
        "no_replay": "Ignore above.",
        "narrative_intro": "Before:",
        "compact_prefix": "[Ctx]",
        "chrono_header": "History:",
    }
    builder = SummaryBuilder(language=custom)
    result = builder.build(["test"], ["reply"])
    assert "--- BEFORE ---" in result
    assert "Human said:" in result


# ── Integration: cache → context ─────────────────────────────────────

def test_build_context_integration():
    cache = VoiceCache(actor="integration")
    cache.add_user("What's 2+2?")
    cache.add_ai("4!")
    cache.complete_turn()
    cache.add_user("And 3+3?")
    cache.add_ai("6!")

    context = cache.build_context()
    assert "2+2" in context
    assert "4!" in context
    assert "3+3" in context
    assert "6!" in context


def test_inject_into_system_instruction():
    cache = VoiceCache(actor="inject")
    cache.add_user("Hello")
    cache.add_ai("Hi!")

    result = cache.inject_into_system_instruction("You are a helpful bot.")
    assert result.startswith("You are a helpful bot.")
    assert "Hello" in result
    assert "Hi!" in result


def test_inject_empty_cache():
    cache = VoiceCache(actor="empty_inject")
    result = cache.inject_into_system_instruction("Base prompt.")
    assert result == "Base prompt."
