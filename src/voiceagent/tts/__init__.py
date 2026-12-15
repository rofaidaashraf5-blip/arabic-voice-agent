"""Speech output behind a small interface."""

from __future__ import annotations

from .base import TTSEngine, TTSEngineUnavailable, available_engines, build_tts
from .espeak_engine import EspeakTTS
from .gtts_engine import GoogleTranslateTTS
from .null_engine import NullTTS

__all__ = [
    "EspeakTTS",
    "GoogleTranslateTTS",
    "NullTTS",
    "TTSEngine",
    "TTSEngineUnavailable",
    "available_engines",
    "build_tts",
]
