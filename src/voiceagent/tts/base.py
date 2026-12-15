"""The speech synthesis interface.

Every engine states two things plainly: whether it needs a network connection,
and whether it can actually run here. The agent never claims the online engine
works offline: :func:`build_tts` refuses to build an engine that is unavailable
instead of silently degrading to a different one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Protocol, runtime_checkable


class TTSEngineUnavailable(RuntimeError):
    """Raised when the requested speech engine cannot run here."""


@runtime_checkable
class TTSEngine(Protocol):
    """Turn text into an audio file."""

    name: str
    requires_network: bool

    def is_available(self) -> bool:
        """Whether this engine can run in the current environment."""
        ...

    def synthesize(self, text: str, out_path: Path) -> Optional[Path]:
        """Render ``text`` to ``out_path``; ``None`` means text only."""
        ...


def build_tts(name: str) -> TTSEngine:
    """Build a speech engine by name, refusing one that cannot run here."""
    from .espeak_engine import EspeakTTS
    from .gtts_engine import GoogleTranslateTTS
    from .null_engine import NullTTS

    key = name.strip().lower()
    engines = {
        "null": NullTTS,
        "local": EspeakTTS,
        "online": GoogleTranslateTTS,
    }
    if key not in engines:
        raise ValueError(f"unknown tts engine {name!r}; pick one of {sorted(engines)}")
    engine = engines[key]()
    if not engine.is_available():
        raise TTSEngineUnavailable(
            f"tts engine {key!r} is not available in this environment"
            + (
                " (install it with `pip install gTTS`; it also needs a network connection)"
                if key == "online"
                else " (install the espeak-ng system package)"
                if key == "local"
                else ""
            )
        )
    return engine


def available_engines() -> Dict[str, bool]:
    """Report which speech engines can run here right now."""
    from .espeak_engine import EspeakTTS
    from .gtts_engine import GoogleTranslateTTS
    from .null_engine import NullTTS

    return {
        "null": NullTTS().is_available(),
        "local": EspeakTTS().is_available(),
        "online": GoogleTranslateTTS().is_available(),
    }
