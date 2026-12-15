"""Local speech recognition with faster-whisper.

The model runs on the CPU with int8 weights, which is what makes it usable on a
small machine. ``DEFAULT_MODEL_SIZE`` is the size measured on this project's
development machine (see the README's "Verified" section); larger models can be
selected with ``--model`` when more memory is available.
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import List, Optional

from ..logging_config import get_logger
from .base import ASREngineUnavailable, Segment, Transcription

LOGGER = get_logger("asr.faster_whisper")

DEFAULT_MODEL_SIZE = "tiny"
SUPPORTED_MODEL_SIZES = ("tiny", "base", "small", "medium", "large-v3")

# Whisper biases its decoding towards the prompt, so giving it the vocabulary of a
# clinic call measurably helps on short Arabic utterances (see the README).
CLINIC_PROMPT_AR = (
    "مكالمة حجز موعد في عيادة أسنان. كلمات متوقعة: كشف، تنظيف، حشو، تقويم، خلع، "
    "أشعة، بكرة، النهاردة، الصبح، بعد الظهر، رقم الموبايل، عايز أحجز، ألغي الحجز."
)


class FasterWhisperASR:
    """faster-whisper on the CPU, no network needed once the model is cached."""

    name = "faster_whisper"
    requires_network = False

    def __init__(
        self,
        model_size: str = DEFAULT_MODEL_SIZE,
        device: str = "cpu",
        compute_type: str = "int8",
        language: str = "ar",
        beam_size: int = 1,
        initial_prompt: Optional[str] = None,
        vad_filter: bool = True,
        condition_on_previous_text: bool = False,
    ) -> None:
        if model_size not in SUPPORTED_MODEL_SIZES:
            raise ValueError(
                f"unsupported model size {model_size!r}; pick one of {SUPPORTED_MODEL_SIZES}"
            )
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self.initial_prompt = initial_prompt
        self.vad_filter = vad_filter
        # One utterance at a time: carrying text across short clips makes the
        # model repeat the previous phrase.
        self.condition_on_previous_text = condition_on_previous_text
        self._model = None

    def is_available(self) -> bool:
        """Whether the ``faster_whisper`` package is importable."""
        return importlib.util.find_spec("faster_whisper") is not None

    def _load_model(self):
        """Load (and cache) the whisper model."""
        if self._model is not None:
            return self._model
        if not self.is_available():
            raise ASREngineUnavailable(
                "faster-whisper is not installed. Install it with "
                "`pip install faster-whisper`, or run the agent in text mode."
            )
        from faster_whisper import WhisperModel  # imported lazily on purpose

        started = time.perf_counter()
        LOGGER.info(
            "loading faster-whisper model %s (%s/%s)",
            self.model_size,
            self.device,
            self.compute_type,
        )
        self._model = WhisperModel(
            self.model_size, device=self.device, compute_type=self.compute_type
        )
        LOGGER.info("model loaded in %.1fs", time.perf_counter() - started)
        return self._model

    def transcribe(self, audio_path: Path) -> Transcription:
        """Transcribe ``audio_path`` into Arabic text with timestamps."""
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"audio file not found: {path}")
        model = self._load_model()

        started = time.perf_counter()
        segments, info = model.transcribe(
            str(path),
            language=self.language,
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
            initial_prompt=self.initial_prompt,
            condition_on_previous_text=self.condition_on_previous_text,
        )
        collected: List[Segment] = []
        for segment in segments:
            collected.append(
                Segment(
                    start=float(segment.start),
                    end=float(segment.end),
                    text=segment.text.strip(),
                )
            )
        elapsed = time.perf_counter() - started
        LOGGER.info(
            "transcribed %s in %.1fs (%d segments)", path.name, elapsed, len(collected)
        )

        text = " ".join(segment.text for segment in collected).strip()
        duration: Optional[float] = getattr(info, "duration", None)
        return Transcription(
            text=text,
            language=getattr(info, "language", self.language),
            duration_seconds=float(duration or 0.0),
            segments=tuple(collected),
            model_size=self.model_size,
            engine=self.name,
        )
