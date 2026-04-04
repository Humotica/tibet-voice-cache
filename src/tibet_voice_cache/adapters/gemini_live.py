"""
Gemini Flash Live adapter.

Integrates tibet-voice-cache with Google's Gemini Live API.
Handles transcription capture and system instruction injection.

Usage:
    from tibet_voice_cache import VoiceCache
    from tibet_voice_cache.adapters.gemini_live import GeminiLiveAdapter
    from google.genai import types

    cache = VoiceCache(actor="user_123", storage_dir="./cache")
    adapter = GeminiLiveAdapter(cache)

    config = adapter.build_config(
        base_instruction="You are a helpful assistant.",
        voice="Kore",
    )

    async with client.aio.live.connect(model=model, config=config) as session:
        # In your relay loop:
        # adapter.on_input_transcript(text)
        # adapter.on_output_transcript(text)
        # adapter.on_turn_complete()
        ...
"""

from __future__ import annotations

from typing import Any

from tibet_voice_cache.adapters.base import BaseAdapter
from tibet_voice_cache.cache import VoiceCache


class GeminiLiveAdapter(BaseAdapter):
    """Adapter for Google Gemini 3.1 Flash Live.

    Builds a LiveConnectConfig with cache context in the system
    instruction. No send_client_content, no history_config —
    clean context injection only.

    Args:
        cache: VoiceCache instance for this actor.
        context_items: How many recent items per side to inject.
    """

    def __init__(self, cache: VoiceCache, context_items: int = 5):
        super().__init__(cache)
        self.context_items = context_items

        # Per-turn accumulators (fragments arrive incrementally)
        self._current_input: list[str] = []
        self._current_output: list[str] = []

    def build_config(
        self,
        base_instruction: str,
        voice: str = "Kore",
        response_modalities: list[str] | None = None,
        **kwargs,
    ) -> Any:
        """Build Gemini LiveConnectConfig with cache context injected.

        Args:
            base_instruction: Your system prompt.
            voice: Gemini voice name (Kore, Puck, Charon, etc.)
            response_modalities: ["AUDIO"], ["TEXT"], or both.

        Returns:
            google.genai.types.LiveConnectConfig
        """
        from google.genai import types

        system_text = self.cache.inject_into_system_instruction(
            base_instruction,
            max_items=self.context_items,
        )

        if response_modalities is None:
            response_modalities = ["AUDIO"]

        return types.LiveConnectConfig(
            response_modalities=response_modalities,
            system_instruction=types.Content(
                parts=[types.Part(text=system_text)]
            ),
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=voice,
                    )
                )
            ),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            **kwargs,
        )

    def on_input_transcript(self, text: str):
        """Called when Gemini sends an input_transcription event.

        Accumulates fragments — call on_turn_complete() to flush.
        """
        if text:
            self._current_input.append(text)

    def on_output_transcript(self, text: str):
        """Called when Gemini sends an output_transcription event.

        Accumulates fragments — call on_turn_complete() to flush.
        """
        if text:
            self._current_output.append(text)

    def on_turn_complete(self):
        """Called when Gemini sends turn_complete.

        Flushes accumulated input/output to the cache.
        """
        input_text = " ".join(self._current_input).strip()
        output_text = " ".join(self._current_output).strip()

        if input_text:
            self.cache.add_user(input_text)
        if output_text:
            self.cache.add_ai(output_text)

        self.cache.complete_turn()

        self._current_input.clear()
        self._current_output.clear()

    def on_session_end(self):
        """Called when the WebSocket session ends.

        Saves any remaining accumulated transcripts and persists cache.
        """
        # Flush any partial turn
        if self._current_input or self._current_output:
            self.on_turn_complete()

        self.cache.save()
