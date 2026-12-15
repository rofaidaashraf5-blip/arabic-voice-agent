"""A speech engine that writes text instead of audio.

This is the default, and it always works. It exists so the whole dialogue can
run on a machine with no sound card, no voice model and no network: the agent
still "says" every line, the line is logged, and the caller sees it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..logging_config import get_logger

LOGGER = get_logger("tts.null")


class NullTTS:
    """Write the utterance to a text file; produce no audio."""

    name = "null"
    requires_network = False

    def is_available(self) -> bool:
        """Always available."""
        return True

    def synthesize(self, text: str, out_path: Path) -> Optional[Path]:
        """Write the spoken text beside where the audio would have gone."""
        target = Path(out_path).with_suffix(".txt")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        LOGGER.debug("wrote text-only utterance to %s", target)
        return target
