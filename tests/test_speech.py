"""Speech engines report honestly whether they can run here."""

from __future__ import annotations

from pathlib import Path

import pytest

from voiceagent.asr import FasterWhisperASR
from voiceagent.asr.base import ASREngineUnavailable
from voiceagent.tts import GoogleTranslateTTS, NullTTS, available_engines, build_tts
from voiceagent.tts.base import TTSEngineUnavailable


def test_null_tts_writes_text_and_needs_nothing(tmp_path: Path) -> None:
    engine = NullTTS()
    assert engine.is_available() is True
    assert engine.requires_network is False
    written = engine.synthesize("أهلاً بيك", tmp_path / "turn.wav")
    assert written is not None
    assert written.suffix == ".txt"
    assert written.read_text(encoding="utf-8") == "أهلاً بيك"


def test_the_online_engine_declares_that_it_needs_a_network() -> None:
    assert GoogleTranslateTTS().requires_network is True


def test_build_tts_refuses_an_engine_that_cannot_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(GoogleTranslateTTS, "is_available", lambda self: False)
    with pytest.raises(TTSEngineUnavailable):
        build_tts("online")


def test_build_tts_builds_the_always_available_engine() -> None:
    assert build_tts("null").name == "null"


def test_unknown_engine_name_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_tts("magic")


def test_available_engines_covers_every_option() -> None:
    assert set(available_engines()) == {"null", "local", "online"}


def test_asr_reports_availability_as_a_boolean() -> None:
    assert isinstance(FasterWhisperASR().is_available(), bool)


def test_asr_rejects_an_unknown_model_size() -> None:
    with pytest.raises(ValueError):
        FasterWhisperASR("gigantic")


def test_asr_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        FasterWhisperASR().transcribe(tmp_path / "missing.wav")


def test_asr_explains_a_missing_dependency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    engine = FasterWhisperASR()
    monkeypatch.setattr(FasterWhisperASR, "is_available", lambda self: False)
    audio = tmp_path / "call.wav"
    audio.write_bytes(b"RIFF0000")
    with pytest.raises(ASREngineUnavailable):
        engine.transcribe(audio)


def test_default_model_size_is_a_supported_size() -> None:
    assert FasterWhisperASR().model_size in ("tiny", "base", "small", "medium", "large-v3")
