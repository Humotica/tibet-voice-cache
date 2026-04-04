"""
Summary builder — formats cached utterances into context text.

Multiple styles available depending on your model and use case.
The output goes into the system instruction, not as fake turns.
"""

from __future__ import annotations

from enum import Enum


class SummaryStyle(Enum):
    """How to format the context summary."""

    LABELED = "labeled"
    """
    Clearly labeled sections:
      === PRIOR CONTEXT ===
      The user previously said:
        - Hello, how are you?
      You previously responded:
        - I'm doing great!
      === END CONTEXT ===
    """

    NARRATIVE = "narrative"
    """
    Natural language narrative:
      Earlier in the conversation, the user asked about the weather
      and you told them it was sunny. They also mentioned they like coffee.
    """

    COMPACT = "compact"
    """
    Minimal format for tight token budgets:
      [Context] User: weather, coffee preference. You: sunny, offered suggestions.
    """

    CHRONOLOGICAL = "chronological"
    """
    Time-ordered dialogue summary:
      Previously discussed:
      1. User asked about weather → You said it's sunny
      2. User mentioned liking coffee → You suggested a café
    """


class SummaryBuilder:
    """Builds context summaries from separated user/AI utterances.

    Args:
        style: Summary formatting style.
        max_chars_per_item: Truncate individual items beyond this length.
        no_replay_instruction: Whether to add "don't replay this" guard.
        language: Language for labels (en, nl, or custom dict).
    """

    # Built-in label translations
    LABELS = {
        "en": {
            "header": "=== PRIOR CONTEXT ===",
            "footer": "=== END CONTEXT ===",
            "user_label": "The user previously said:",
            "ai_label": "You previously responded:",
            "no_replay": "Do NOT respond to the above context unless the user refers to it. Just start a new conversation.",
            "narrative_intro": "Earlier in the conversation:",
            "compact_prefix": "[Context]",
            "chrono_header": "Previously discussed:",
        },
        "nl": {
            "header": "=== EERDER BESPROKEN ===",
            "footer": "=== EINDE CONTEXT ===",
            "user_label": "De gebruiker zei eerder:",
            "ai_label": "Jij antwoordde eerder:",
            "no_replay": "Reageer NIET op bovenstaande context tenzij de gebruiker ernaar verwijst. Begin gewoon een nieuw gesprek.",
            "narrative_intro": "Eerder in het gesprek:",
            "compact_prefix": "[Context]",
            "chrono_header": "Eerder besproken:",
        },
    }

    def __init__(
        self,
        style: SummaryStyle = SummaryStyle.LABELED,
        max_chars_per_item: int = 150,
        no_replay_instruction: bool = True,
        language: str | dict = "en",
    ):
        self.style = style
        self.max_chars_per_item = max_chars_per_item
        self.no_replay_instruction = no_replay_instruction

        if isinstance(language, dict):
            self.labels = language
        else:
            self.labels = self.LABELS.get(language, self.LABELS["en"])

    def set_language(self, language: str | dict):
        """Change label language after construction.

        Args:
            language: "en", "nl", or a custom labels dict.
        """
        if isinstance(language, dict):
            self.labels = language
        else:
            self.labels = self.LABELS.get(language, self.LABELS["en"])

    def build(self, user_texts: list[str], ai_texts: list[str]) -> str:
        """Build context summary from user and AI text lists.

        Returns empty string if both lists are empty.
        """
        if not user_texts and not ai_texts:
            return ""

        if self.style == SummaryStyle.LABELED:
            return self._build_labeled(user_texts, ai_texts)
        elif self.style == SummaryStyle.NARRATIVE:
            return self._build_narrative(user_texts, ai_texts)
        elif self.style == SummaryStyle.COMPACT:
            return self._build_compact(user_texts, ai_texts)
        elif self.style == SummaryStyle.CHRONOLOGICAL:
            return self._build_chronological(user_texts, ai_texts)
        else:
            return self._build_labeled(user_texts, ai_texts)

    def _truncate(self, text: str) -> str:
        if len(text) > self.max_chars_per_item:
            return text[:self.max_chars_per_item] + "..."
        return text

    def _build_labeled(self, user_texts: list[str], ai_texts: list[str]) -> str:
        parts = [self.labels["header"]]

        if user_texts:
            parts.append(self.labels["user_label"])
            for text in user_texts:
                parts.append(f"  - {self._truncate(text)}")

        if ai_texts:
            parts.append(self.labels["ai_label"])
            for text in ai_texts:
                parts.append(f"  - {self._truncate(text)}")

        parts.append(self.labels["footer"])

        if self.no_replay_instruction:
            parts.append(self.labels["no_replay"])

        return "\n".join(parts)

    def _build_narrative(self, user_texts: list[str], ai_texts: list[str]) -> str:
        parts = [self.labels["narrative_intro"]]

        # Interleave for natural flow
        max_len = max(len(user_texts), len(ai_texts))
        for i in range(max_len):
            if i < len(user_texts):
                parts.append(f"- The user said: \"{self._truncate(user_texts[i])}\"")
            if i < len(ai_texts):
                parts.append(f"- You replied: \"{self._truncate(ai_texts[i])}\"")

        if self.no_replay_instruction:
            parts.append("")
            parts.append(self.labels["no_replay"])

        return "\n".join(parts)

    def _build_compact(self, user_texts: list[str], ai_texts: list[str]) -> str:
        prefix = self.labels["compact_prefix"]
        user_summary = ", ".join(self._truncate(t) for t in user_texts) if user_texts else "(none)"
        ai_summary = ", ".join(self._truncate(t) for t in ai_texts) if ai_texts else "(none)"
        result = f"{prefix} User: {user_summary}. You: {ai_summary}."

        if self.no_replay_instruction:
            result += f" {self.labels['no_replay']}"

        return result

    def _build_chronological(self, user_texts: list[str], ai_texts: list[str]) -> str:
        parts = [self.labels["chrono_header"]]

        max_len = max(len(user_texts), len(ai_texts))
        for i in range(max_len):
            user_part = self._truncate(user_texts[i]) if i < len(user_texts) else "..."
            ai_part = self._truncate(ai_texts[i]) if i < len(ai_texts) else "..."
            parts.append(f"  {i + 1}. User: {user_part} -> You: {ai_part}")

        if self.no_replay_instruction:
            parts.append("")
            parts.append(self.labels["no_replay"])

        return "\n".join(parts)
