"""A scripted demo call: no audio, no API key, no network.

Running the demo drives the real dialogue manager, the real rule based
understanding and the real SQLite store, then writes the same three artefacts a
live call produces. The booking it prints is a genuine row in the database.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .booking.store import AppointmentStore
from .config import ClinicConfig, default_config
from .dialogue.manager import DialogueManager
from .logging_config import get_logger
from .models import CallSession
from .nlu.rules import RuleBasedNLU
from .outputs.writers import SessionWriter

LOGGER = get_logger("demo")

PHONE = "01012345678"


@dataclass(frozen=True)
class ScriptedCall:
    """One scripted conversation: a label, a description and the caller's lines."""

    label: str
    description: str
    utterances: Tuple[str, ...]


BOOKING_CALL = ScriptedCall(
    label="booked",
    description="A caller books a check-up for tomorrow morning and confirms it.",
    utterances=(
        "السلام عليكم",
        "ايوه عايز أحجز ميعاد",
        "اسمي أحمد محمود",
        "عايز كشف",
        "بكرة",
        "الساعة 10 الصبح",
        "رقمي 01012345678",
        "تمام",
        "شكراً، سلام",
    ),
)

ESCALATION_CALL = ScriptedCall(
    label="escalated",
    description="A caller asks for a person, so the call is handed to the clinic team.",
    utterances=(
        "مساء الخير",
        "عايز أتكلم مع حد من العيادة",
    ),
)

CANCELLATION_CALL = ScriptedCall(
    label="cancelled",
    description="The same caller calls back and cancels, which frees the slot again.",
    utterances=(
        "عايز ألغي حجزي",
        "01012345678",
        "ايوه",
    ),
)


@dataclass
class DemoRun:
    """Everything one demo run produced."""

    out_dir: Path
    db_path: Path
    calls: List[Tuple[ScriptedCall, CallSession, Dict[str, Path]]] = field(
        default_factory=list
    )
    counts: Dict[str, int] = field(default_factory=dict)

    @property
    def booking(self):
        """The first confirmed booking produced by the run, if any."""
        for _call, session, _files in self.calls:
            if session.booking is not None and session.booking.status == "confirmed":
                return session.booking
        return None

    def as_dict(self) -> Dict[str, object]:
        """Return a JSON-friendly summary of the run."""
        booking = self.booking
        return {
            "out_dir": str(self.out_dir),
            "db_path": str(self.db_path),
            "calls": [
                {
                    "label": call.label,
                    "session_id": session.session_id,
                    "outcome": session.outcome,
                    "final_state": session.final_state,
                    "turns": len(session.turns),
                    "booking": None if session.booking is None else session.booking.as_dict(),
                    "files": {key: str(value) for key, value in files.items()},
                }
                for call, session, files in self.calls
            ],
            "booking": None if booking is None else booking.as_dict(),
            "appointment_counts": dict(self.counts),
        }


def _print_call(call: ScriptedCall, session: CallSession, files: Dict[str, Path]) -> None:
    """Print one call the way a reviewer wants to read it."""
    print("")
    print(f"=== {call.label}: {call.description}")
    print(f"    session {session.session_id}")
    print("")
    for turn in session.turns:
        if turn.speaker == "caller":
            print(f"CALLER: {turn.text_ar}")
        else:
            print(f"AGENT : {turn.text_ar}")
    print("")
    print("  state transitions")
    for transition in session.transitions:
        print(
            f"    turn {transition.turn:02d}: {transition.from_state} -> "
            f"{transition.to_state} ({transition.trigger})"
        )
    print("")
    print(f"  outcome : {session.outcome} (final state {session.final_state})")
    if session.booking is not None:
        booking = session.booking
        print(
            f"  booking : {booking.booking_id.upper()} | {booking.slot_date} "
            f"{booking.slot_time} | {booking.service} | {booking.patient_name} | "
            f"{booking.phone} | {booking.status}"
        )
    if session.escalated:
        print(f"  escalated to a human: {session.escalation_reason}")
    print(f"  files   : {files['transcript']}")
    print(f"            {files['state']}")
    print(f"            {files['summary']}")


def run_demo(
    out_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
    today: Optional[date] = None,
    include_cancel: bool = False,
    config: Optional[ClinicConfig] = None,
    verbose: bool = True,
    now: Optional[Callable[[], datetime]] = None,
) -> DemoRun:
    """Run the scripted calls against a fresh database and write their artefacts."""
    clinic = config or default_config()
    run_day = today or date.today()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = Path(out_dir) if out_dir is not None else Path("runs") / f"demo-{stamp}"
    output.mkdir(parents=True, exist_ok=True)
    database = Path(db_path) if db_path is not None else output / "appointments.db"

    calls: Sequence[ScriptedCall] = (
        (BOOKING_CALL, ESCALATION_CALL, CANCELLATION_CALL)
        if include_cancel
        else (BOOKING_CALL, ESCALATION_CALL)
    )

    store = AppointmentStore(database, clinic, now=now)
    writer = SessionWriter(output, clinic)
    run = DemoRun(out_dir=output, db_path=database)
    try:
        for call in calls:
            manager = DialogueManager(clinic, store, RuleBasedNLU(), today=run_day)
            manager.run_script(list(call.utterances))
            manager.close()
            files = writer.write(manager.session, label=call.label)
            run.calls.append((call, manager.session, files))
            LOGGER.info(
                "call %s finished in %s (%s)",
                call.label,
                manager.session.final_state,
                manager.session.outcome,
            )
            if verbose:
                _print_call(call, manager.session, files)
        run.counts = store.counts_by_status()
    finally:
        store.close()

    manifest = output / "demo-run.json"
    manifest.write_text(
        json.dumps(run.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if verbose:
        print("")
        print("=== run summary")
        print(f"  database       : {database}")
        print(f"  appointments   : {run.counts}")
        booking = run.booking
        if booking is not None:
            print(
                f"  real booking   : {booking.booking_id.upper()} | {booking.slot_date} "
                f"{booking.slot_time} | {booking.service} | {booking.patient_name} | "
                f"{booking.status}"
            )
        else:
            print("  real booking   : none")
        print(f"  run manifest   : {manifest}")
    return run
