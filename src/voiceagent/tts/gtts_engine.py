"""Online speech synthesis through Google Translate's voice.

This engine needs a network connection on every call. It is never used as a
silent fallback: if it is selected and the network or the package is missing,
the agent raises instead of pretending it spoke.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Optional

from ..logging_config import get_logger

LOGGER = get_logger("tts.gtts")


class GoogleTranslateTTS:
    """Online text to speech through the ``gTTS`` package."""

    name = "online"
    requires_network = True

    def __init__(self, language: str = "ar", slow: bool = False) -> None:
        self.language = language
        self.slow = slow

    def is_available(self) -> bool:
        """Whether the ``gTTS`` package is importable."""
        return importlib.util.find_spec("gtts") is not None

    def synthesize(self, text: str, out_path: Path) -> Optional[Path]:
        """Render Arabic text to an mp3 file; requires a network connection."""
        if not self.is_available():
            raise ImportError("gTTS is not installed (pip install gTTS)")
        from gtts import gTTS

        target = Path(out_path).with_suffix(".mp3")
        target.parent.mkdir(parents=True, exist_ok=True)
        LOGGER.info("synthesising %d characters online", len(text))
        gTTS(text=text, lang=self.language, slow=self.slow).save(str(target))
        return target
