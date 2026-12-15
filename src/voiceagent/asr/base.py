"""The speech recognition interface.

The dialogue never imports a speech library directly: it takes an
:class:`ASREngine`, so the same conversation can be driven from a microphone, a
wav file, or plain text typed into the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Tuple, runtime_checkable


class ASREngineUnavailable(RuntimeError):
    """Raised when the requested speech engine is not installed."""


@dataclass(frozen=True)
class Segment:
    """One recognised stretch of audio."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Transcription:
    """The result of running speech recognition over one audio file."""

    text: str
    language: str
    duration_seconds: float
    segments: Tuple[Segment, ...] = field(default_factory=tuple)
    model_size: str = ""
    engine: str = ""


@runtime_checkable
class ASREngine(Protocol):
    """Turn an audio file into text."""

    name: str
    requires_network: bool
    model_size: str

    def is_available(self) -> bool:
        """Whether this engine can run in the current environment."""
        ...

    def transcribe(self, audio_path: Path) -> Transcription:
        """Transcribe one audio file."""
        ...
