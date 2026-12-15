"""Offline speech synthesis with espeak-ng.

espeak-ng is a small system binary with an Arabic voice, so this path needs no
network and no API key. It is not installed by default; the Dockerfile installs
it so the container has a real offline voice.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional

from ..logging_config import get_logger

LOGGER = get_logger("tts.espeak")


class EspeakTTS:
    """Local text to speech through the espeak-ng binary."""

    name = "local"
    requires_network = False

    def __init__(self, voice: str = "ar", speed: int = 150) -> None:
        self.voice = voice
        self.speed = speed

    @staticmethod
    def _binary() -> Optional[str]:
        return shutil.which("espeak-ng") or shutil.which("espeak")

    def is_available(self) -> bool:
        """Whether an espeak binary is on the PATH."""
        return self._binary() is not None

    def synthesize(self, text: str, out_path: Path) -> Optional[Path]:
        """Render Arabic text to a wav file."""
        binary = self._binary()
        if binary is None:
            raise FileNotFoundError("espeak-ng is not installed")
        target = Path(out_path).with_suffix(".wav")
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [binary, "-v", self.voice, "-s", str(self.speed), "-w", str(target), text],
            check=True,
            capture_output=True,
        )
        LOGGER.debug("wrote %s", target)
        return target
