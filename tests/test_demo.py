"""The one command demo produces a real booking record and real artefacts."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

from voiceagent.booking.store import AppointmentStore
from voiceagent.config import default_config
from voiceagent.demo import run_demo

TODAY = date(2026, 12, 15)
NOW = datetime(2026, 12, 15, 8, 0, 0)


def test_the_demo_books_and_confirms_a_real_appointment(tmp_path: Path) -> None:
    run = run_demo(out_dir=tmp_path / "demo", today=TODAY, now=lambda: NOW, verbose=False)

    assert run.booking is not None
    assert run.booking.status == "confirmed"
    assert run.booking.patient_name == "أحمد محمود"
    assert run.booking.phone == "01012345678"

    store = AppointmentStore(run.db_path, default_config(), now=lambda: NOW)
    try:
        assert store.get(run.booking.booking_id).status == "confirmed"
    finally:
        store.close()


def test_the_demo_writes_a_transcript_a_state_record_and_a_summary(tmp_path: Path) -> None:
    run = run_demo(out_dir=tmp_path / "demo", today=TODAY, now=lambda: NOW, verbose=False)
    _call, session, files = run.calls[0]

    assert session.outcome == "booked"
    for path in files.values():
        assert Path(path).exists()

    state = json.loads(Path(files["state"]).read_text(encoding="utf-8"))
    assert state["outcome"] == "booked"
    assert state["booking"]["status"] == "confirmed"
    assert len(state["transitions"]) >= 5

    transcript = Path(files["transcript"]).read_text(encoding="utf-8")
    assert "CALLER" in transcript and "AGENT" in transcript


def test_the_second_scripted_call_escalates_to_a_human(tmp_path: Path) -> None:
    run = run_demo(out_dir=tmp_path / "demo", today=TODAY, now=lambda: NOW, verbose=False)
    _call, session, _files = run.calls[1]

    assert session.escalated is True
    assert session.escalation_reason == "caller_asked_for_human"
    assert session.booking is None


def test_the_cancellation_call_frees_the_slot(tmp_path: Path) -> None:
    run = run_demo(
        out_dir=tmp_path / "demo",
        today=TODAY,
        now=lambda: NOW,
        include_cancel=True,
        verbose=False,
    )
    assert run.counts.get("cancelled") == 1
    _call, session, _files = run.calls[2]
    assert session.outcome == "cancelled"


def test_the_run_manifest_is_written(tmp_path: Path) -> None:
    run = run_demo(out_dir=tmp_path / "demo", today=TODAY, now=lambda: NOW, verbose=False)
    manifest = json.loads((run.out_dir / "demo-run.json").read_text(encoding="utf-8"))

    assert manifest["booking"]["status"] == "confirmed"
    assert len(manifest["calls"]) == 2
    assert manifest["appointment_counts"] == {"confirmed": 1}
