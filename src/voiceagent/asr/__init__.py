"""Speech recognition behind a small interface."""

from __future__ import annotations

from .base import ASREngine, ASREngineUnavailable, Segment, Transcription
from .faster_whisper_engine import FasterWhisperASR

__all__ = [
    "ASREngine",
    "ASREngineUnavailable",
    "FasterWhisperASR",
    "Segment",
    "Transcription",
]
