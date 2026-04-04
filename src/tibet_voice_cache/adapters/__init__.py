"""
Adapters for specific voice AI platforms.

Each adapter knows how to integrate tibet-voice-cache with
a particular streaming voice API.
"""

from tibet_voice_cache.adapters.base import BaseAdapter

__all__ = ["BaseAdapter"]
