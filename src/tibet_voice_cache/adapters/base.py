"""
Base adapter — interface for platform-specific integrations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from tibet_voice_cache.cache import VoiceCache


class BaseAdapter(ABC):
    """Base class for voice platform adapters.

    Subclass this to integrate tibet-voice-cache with your
    streaming voice platform (Gemini Live, OpenAI Realtime, etc.)
    """

    def __init__(self, cache: VoiceCache):
        self.cache = cache

    @abstractmethod
    def build_config(self, base_instruction: str, **kwargs) -> Any:
        """Build platform-specific config with cache context injected.

        Returns whatever config object your platform needs.
        """
        ...

    @abstractmethod
    def on_input_transcript(self, text: str):
        """Called when user speech is transcribed."""
        ...

    @abstractmethod
    def on_output_transcript(self, text: str):
        """Called when AI response is transcribed."""
        ...

    @abstractmethod
    def on_turn_complete(self):
        """Called when a conversational turn completes."""
        ...
