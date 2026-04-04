"""
Core voice cache — separated user/AI conversation storage.

The key insight: streaming voice models (Gemini Live, OpenAI Realtime)
get confused when you inject raw user/model turns as history.
They replay, respond to themselves, or lose track of who said what.

tibet-voice-cache solves this by:
1. Storing user utterances and AI responses separately
2. Building a flat context summary for the system instruction
3. No fake turns, no role confusion — just clean context
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from tibet_voice_cache.summary import SummaryBuilder, SummaryStyle


@dataclass
class CacheEntry:
    """Single utterance with metadata."""
    text: str
    timestamp: float = field(default_factory=time.time)
    turn_id: Optional[int] = None
    metadata: dict = field(default_factory=dict)


class VoiceCache:
    """Separated user/AI conversation cache.

    Stores what the user said and what the AI said as two independent
    streams. Builds context summaries for injection into system
    instructions — no raw turn replay.

    Args:
        actor: Unique identifier for this conversation (user ID, device ID, etc.)
        max_turns: Maximum utterances to keep per side (default: 10)
        storage_dir: Directory for persistent JSON storage (default: in-memory only)
        summary_style: How to format the context summary
    """

    def __init__(
        self,
        actor: str,
        max_turns: int = 10,
        storage_dir: Optional[str | Path] = None,
        summary_style: SummaryStyle = SummaryStyle.LABELED,
    ):
        self.actor = actor
        self.max_turns = max_turns
        self.summary_builder = SummaryBuilder(style=summary_style)

        self._user_said: list[CacheEntry] = []
        self._ai_said: list[CacheEntry] = []
        self._turn_counter: int = 0

        # Persistent storage
        self._storage_dir: Optional[Path] = None
        if storage_dir:
            self._storage_dir = Path(storage_dir)
            self._storage_dir.mkdir(parents=True, exist_ok=True)
            self._load()

    # ── Add utterances ───────────────────────────────────────────────

    def add_user(self, text: str, **metadata) -> CacheEntry:
        """Record what the user said."""
        text = text.strip()
        if not text:
            return CacheEntry(text="")

        entry = CacheEntry(
            text=text,
            turn_id=self._turn_counter,
            metadata=metadata,
        )
        self._user_said.append(entry)
        self._trim()
        self._auto_save()
        return entry

    def add_ai(self, text: str, **metadata) -> CacheEntry:
        """Record what the AI said."""
        text = text.strip()
        if not text:
            return CacheEntry(text="")

        entry = CacheEntry(
            text=text,
            turn_id=self._turn_counter,
            metadata=metadata,
        )
        self._ai_said.append(entry)
        self._trim()
        self._auto_save()
        return entry

    def complete_turn(self):
        """Mark the end of a conversational turn (user spoke, AI responded)."""
        self._turn_counter += 1

    # ── Bulk operations (for session-end saves) ──────────────────────

    def add_session_transcripts(
        self,
        user_texts: list[str],
        ai_texts: list[str],
    ):
        """Add a batch of transcripts from a completed session.

        Typical usage: call this when a voice session ends, passing
        the accumulated input/output transcriptions.
        """
        for i, text in enumerate(user_texts):
            if text and text.strip():
                self._user_said.append(CacheEntry(
                    text=text.strip(),
                    turn_id=self._turn_counter + i,
                ))
        for i, text in enumerate(ai_texts):
            if text and text.strip():
                self._ai_said.append(CacheEntry(
                    text=text.strip(),
                    turn_id=self._turn_counter + i,
                ))

        self._turn_counter += max(len(user_texts), len(ai_texts))
        self._trim()
        self._auto_save()

    # ── Context building ─────────────────────────────────────────────

    def build_context(self, max_items: int = 5) -> str:
        """Build a context summary for injection into a system instruction.

        Returns a flat text block that can be appended to your model's
        system instruction. No role tags, no fake turns.

        Args:
            max_items: How many recent items per side to include.
        """
        user_texts = [e.text for e in self._user_said[-max_items:]]
        ai_texts = [e.text for e in self._ai_said[-max_items:]]
        return self.summary_builder.build(user_texts, ai_texts)

    def inject_into_system_instruction(
        self,
        base_instruction: str,
        max_items: int = 5,
    ) -> str:
        """Convenience: append context summary to a system instruction.

        Args:
            base_instruction: Your model's base system prompt.
            max_items: How many recent items per side to include.

        Returns:
            The combined system instruction with context appended.
        """
        context = self.build_context(max_items=max_items)
        if not context:
            return base_instruction
        return f"{base_instruction}\n\n{context}"

    # ── Properties ───────────────────────────────────────────────────

    @property
    def user_said(self) -> list[str]:
        """All stored user utterances as plain strings."""
        return [e.text for e in self._user_said]

    @property
    def ai_said(self) -> list[str]:
        """All stored AI utterances as plain strings."""
        return [e.text for e in self._ai_said]

    @property
    def is_empty(self) -> bool:
        """True if no utterances stored."""
        return not self._user_said and not self._ai_said

    @property
    def turn_count(self) -> int:
        """Number of completed turns."""
        return self._turn_counter

    def __len__(self) -> int:
        return len(self._user_said) + len(self._ai_said)

    def __repr__(self) -> str:
        return (
            f"VoiceCache(actor={self.actor!r}, "
            f"user={len(self._user_said)}, "
            f"ai={len(self._ai_said)})"
        )

    # ── Clear / reset ────────────────────────────────────────────────

    def clear(self):
        """Clear all cached utterances."""
        self._user_said.clear()
        self._ai_said.clear()
        self._turn_counter = 0
        self._auto_save()

    # ── Persistence ──────────────────────────────────────────────────

    def _safe_key(self) -> str:
        return self.actor.replace("/", "_").replace(":", "_").replace("@", "_").replace(" ", "_")

    def _storage_path(self) -> Optional[Path]:
        if not self._storage_dir:
            return None
        return self._storage_dir / f"{self._safe_key()}.json"

    def _load(self):
        path = self._storage_path()
        if not path or not path.exists():
            return
        try:
            data = json.loads(path.read_text())
            for item in data.get("user_said", []):
                if isinstance(item, str):
                    self._user_said.append(CacheEntry(text=item))
                elif isinstance(item, dict):
                    self._user_said.append(CacheEntry(
                        text=item.get("text", ""),
                        timestamp=item.get("timestamp", 0),
                        turn_id=item.get("turn_id"),
                        metadata=item.get("metadata", {}),
                    ))
            for item in data.get("ai_said", []):
                if isinstance(item, str):
                    self._ai_said.append(CacheEntry(text=item))
                elif isinstance(item, dict):
                    self._ai_said.append(CacheEntry(
                        text=item.get("text", ""),
                        timestamp=item.get("timestamp", 0),
                        turn_id=item.get("turn_id"),
                        metadata=item.get("metadata", {}),
                    ))
            self._turn_counter = data.get("turn_counter", 0)
            self._trim()
        except Exception:
            pass

    def _auto_save(self):
        path = self._storage_path()
        if not path:
            return
        self.save()

    def save(self):
        """Persist cache to disk (if storage_dir was configured)."""
        path = self._storage_path()
        if not path:
            return

        data = {
            "actor": self.actor,
            "user_said": [
                {"text": e.text, "timestamp": e.timestamp, "turn_id": e.turn_id, "metadata": e.metadata}
                for e in self._user_said
            ],
            "ai_said": [
                {"text": e.text, "timestamp": e.timestamp, "turn_id": e.turn_id, "metadata": e.metadata}
                for e in self._ai_said
            ],
            "turn_counter": self._turn_counter,
            "updated": datetime.now(timezone.utc).isoformat(),
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2))

    def _trim(self):
        self._user_said = self._user_said[-self.max_turns:]
        self._ai_said = self._ai_said[-self.max_turns:]

    # ── Migration helper ─────────────────────────────────────────────

    @classmethod
    def from_mixed_history(
        cls,
        history: list[dict],
        actor: str = "migrated",
        **kwargs,
    ) -> "VoiceCache":
        """Create a VoiceCache from legacy mixed user/assistant turn history.

        Converts [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
        to separated cache format.
        """
        cache = cls(actor=actor, **kwargs)
        for msg in history:
            content = msg.get("content", "").strip()
            if not content:
                continue
            if msg.get("role") == "user":
                cache.add_user(content)
            else:
                cache.add_ai(content)
            cache.complete_turn()
        return cache
