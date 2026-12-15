"""The audio path: recognition in, the same dialogue out.

These tests use a stub recogniser so they run without the optional speech
dependency and without audio hardware. What they pin is the wiring: recognised
text becomes caller turns in order, the dialogue books when the text is right,
and it escalates instead of booking when the text is wrong.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Iterator, List, Sequence

import pytest

from voiceagent.asr.base import Segment, Transcription
from voiceagent.demo import run_audio_demo, transcribe_turns

TODAY = date(2026, 12, 15)


class StubEngine:
    """A recogniser that returns prepared text, one utterance at a time."""

    name = "stub"
    requires_network = False
    model_size = "stub"

    def __init__(self, texts: Sequence[str], segments: Sequence[str] = ()) -> None:
        self._texts: Iterator[str] = iter(texts)
        self._segments: List[str] = list(segments)

    def is_available(self) -> bool:
        return True

    def transcribe(self, audio_path: Path) -> Transcription:
        if self._segments:
            segments = tuple(
                Segment(start=float(i), end=float(i) + 1.0, text=text)
                for i, text in enumerate(self._segments)
            )
            return Transcription(
                text=" ".join(self._segments),
                language="ar",
                duration_seconds=float(len(self._segments)),
                segments=segments,
                model_size="stub",
                engine="stub",
            )
        return Transcription(
            text=next(self._texts),
            language="ar",
            duration_seconds=1.0,
            segments=(),
            model_size="stub",
            engine="stub",
        )


def make_audio_dir(tmp_path: Path, count: int = 8) -> Path:
    """Create a directory of empty wav files, one per scripted turn."""
    audio = tmp_path / "audio"
    audio.mkdir()
    for index in range(1, count + 1):
        (audio / f"turn-{index:02d}.wav").write_bytes(b"RIFF0000WAVE")
    return audio


GOOD_TURNS = [
    "السلام عليكم",
    "عايز أحجز",
    "اسمي أحمد محمود",
    "عايز كشف",
    "بكرة",
    "الساعة 10 الصبح",
    "رقمي 01012345678",
    "تمام",
]

BAD_TURNS = ["ممم", "مش عارف", "حاجة كده", "ايه", "مممم", "لا", "مش", "ايه"]


def test_recognised_turns_drive_a_real_booking(tmp_path: Path) -> None:
    audio = make_audio_dir(tmp_path)
    run = run_audio_demo(
        audio,
        out_dir=tmp_path / "out",
        today=TODAY,
        engine=StubEngine(GOOD_TURNS),
        verbose=False,
    )

    assert run.booking is not None
    assert run.booking.status == "confirmed"
    assert run.booking.slot_time == "10:00"
    assert run.booking.phone == "01012345678"


def test_the_audio_run_writes_its_artefacts_and_a_manifest(tmp_path: Path) -> None:
    audio = make_audio_dir(tmp_path)
    run = run_audio_demo(
        audio,
        out_dir=tmp_path / "out",
        today=TODAY,
        engine=StubEngine(GOOD_TURNS),
        verbose=False,
    )

    _call, session, files = run.calls[0]
    assert session.outcome == "booked"
    for path in files.values():
        assert Path(path).exists()

    manifest = json.loads((run.out_dir / "audio-demo.json").read_text(encoding="utf-8"))
    assert manifest["model"] == "stub"
    assert len(manifest["turns"]) == len(GOOD_TURNS)
    assert manifest["turns"][0]["heard"] == "السلام عليكم"
    assert manifest["booking"]["status"] == "confirmed"


def test_unusable_recognition_escalates_instead_of_booking(tmp_path: Path) -> None:
    audio = make_audio_dir(tmp_path)
    run = run_audio_demo(
        audio,
        out_dir=tmp_path / "out",
        today=TODAY,
        engine=StubEngine(BAD_TURNS),
        verbose=False,
    )

    _call, session, _files = run.calls[0]
    assert session.booking is None
    assert session.escalated is True
    assert session.outcome == "escalated"
    assert run.counts == {}


def test_a_single_file_uses_its_segments_as_turns(tmp_path: Path) -> None:
    audio = tmp_path / "call.wav"
    audio.write_bytes(b"RIFF0000WAVE")
    engine = StubEngine([], segments=GOOD_TURNS[:3])

    turns = transcribe_turns(audio, engine)

    assert [text for _source, text in turns] == GOOD_TURNS[:3]
    assert turns[0][0].startswith("call.wav segment 1")


def test_a_missing_audio_path_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        transcribe_turns(tmp_path / "nope.wav", StubEngine(["x"]))
