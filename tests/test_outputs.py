"""Each call leaves a transcript, a JSON state record and a readable summary."""

from __future__ import annotations

import json
from pathlib import Path

from voiceagent.config import ClinicConfig
from voiceagent.demo import BOOKING_CALL
from voiceagent.dialogue.manager import DialogueManager
from voiceagent.outputs.writers import SessionWriter


def test_three_artefacts_are_written(
    manager: DialogueManager, tmp_path: Path, config: ClinicConfig
) -> None:
    manager.run_script(list(BOOKING_CALL.utterances))
    manager.close()

    files = SessionWriter(tmp_path, config).write(manager.session, label="test")
    assert set(files) == {"transcript", "state", "summary"}
    for path in files.values():
        assert path.exists() and path.stat().st_size > 0


def test_the_state_record_holds_the_booking_and_the_transitions(
    manager: DialogueManager, tmp_path: Path, config: ClinicConfig
) -> None:
    manager.run_script(list(BOOKING_CALL.utterances))
    manager.close()
    files = SessionWriter(tmp_path, config).write(manager.session, label="test")

    state = json.loads(files["state"].read_text(encoding="utf-8"))
    assert state["outcome"] == "booked"
    assert state["booking"]["status"] == "confirmed"
    assert state["slots"]["phone"]["value"] == "01012345678"
    assert state["transitions"][-1]["to_state"] == "ENDED"
    assert state["turns"][0]["speaker"] == "agent"


def test_the_transcript_is_bilingual_and_shows_the_machine(
    manager: DialogueManager, tmp_path: Path, config: ClinicConfig
) -> None:
    manager.run_script(list(BOOKING_CALL.utterances))
    manager.close()
    files = SessionWriter(tmp_path, config).write(manager.session, label="test")
    transcript = files["transcript"].read_text(encoding="utf-8")

    assert "CALLER" in transcript
    assert "AGENT" in transcript
    assert "EN:" in transcript
    assert "State transitions" in transcript
    assert "COLLECT -> CONFIRM" in transcript


def test_the_summary_names_the_booking(
    manager: DialogueManager, tmp_path: Path, config: ClinicConfig
) -> None:
    manager.run_script(list(BOOKING_CALL.utterances))
    manager.close()
    files = SessionWriter(tmp_path, config).write(manager.session, label="test")
    summary = files["summary"].read_text(encoding="utf-8")

    assert "# Call summary" in summary
    assert manager.session.booking is not None
    assert manager.session.booking.booking_id.upper() in summary
    assert "01012345678" in summary
