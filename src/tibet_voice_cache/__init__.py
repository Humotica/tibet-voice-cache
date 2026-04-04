"""
tibet-voice-cache — Conversation memory for streaming voice AI.

Separated user/AI cache that gives your voice model memory
without role confusion. Works with Gemini Live, OpenAI Realtime,
and any streaming voice model.

Usage:
    from tibet_voice_cache import VoiceCache

    cache = VoiceCache(actor="user_123")
    cache.add_user("What's the weather like?")
    cache.add_ai("It's sunny and 22 degrees!")

    # Inject into your next session's system instruction
    context = cache.build_context()

Part of the TIBET ecosystem — Traceable Intent-Based Event Tokens.
https://github.com/humoticaOS/tibet-voice-cache
"""

from tibet_voice_cache.cache import VoiceCache
from tibet_voice_cache.summary import SummaryBuilder, SummaryStyle

__version__ = "0.1.0"
__all__ = ["VoiceCache", "SummaryBuilder", "SummaryStyle"]
