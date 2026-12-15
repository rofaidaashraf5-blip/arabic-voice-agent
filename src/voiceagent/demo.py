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

from .asr.base import ASREngine, ASREngineUnavailable
from .asr.faster_whisper_engine import CLINIC_PROMPT_AR, DEFAULT_MODEL_SIZE, FasterWhisperASR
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


def transcribe_turns(audio_path: Path, engine: ASREngine) -> List[Tuple[str, str]]:
    """Turn an audio file or directory into the caller's turns, in order.

    A directory contributes one turn per wav file (the per-turn recordings in
    ``docs/sample_audio``), sorted by name. A single file contributes one turn
    per recognised segment, so a whole call can be fed in as one recording.
    """
    path = Path(audio_path)
    if path.is_dir():
        files = sorted(path.glob("turn-*.wav")) or sorted(path.glob("*.wav"))
        if not files:
            raise FileNotFoundError(f"no wav files in {path}")
        return [(file.name, engine.transcribe(file).text) for file in files]
    if not path.exists():
        raise FileNotFoundError(f"audio file not found: {path}")
    transcription = engine.transcribe(path)
    if len(transcription.segments) > 1:
        return [
            (f"{path.name} segment {index}", segment.text)
            for index, segment in enumerate(transcription.segments, start=1)
        ]
    return [(path.name, transcription.text)]


def run_audio_demo(
    audio_path: Path,
    out_dir: Optional[Path] = None,
    db_path: Optional[Path] = None,
    today: Optional[date] = None,
    engine: Optional[ASREngine] = None,
    config: Optional[ClinicConfig] = None,
    verbose: bool = True,
) -> DemoRun:
    """Run one call where the caller's turns come from audio instead of a script.

    Speech recognition produces the text, then the same dialogue manager, the
    same validators and the same booking store take over. If recognition mangles
    a slot the agent asks again, and after the clarification limit it hands the
    call to a human rather than booking something it did not hear.
    """
    clinic = config or default_config()
    run_day = today or date.today()
    recogniser = engine or FasterWhisperASR(
        model_size=DEFAULT_MODEL_SIZE,
        language="ar",
        beam_size=5,
        initial_prompt=CLINIC_PROMPT_AR,
    )
    if not recogniser.is_available():
        raise ASREngineUnavailable(
            "speech recognition needs the optional dependency: pip install faster-whisper"
        )

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = Path(out_dir) if out_dir is not None else Path("runs") / f"audio-demo-{stamp}"
    output.mkdir(parents=True, exist_ok=True)
    database = Path(db_path) if db_path is not None else output / "appointments.db"

    turns = transcribe_turns(Path(audio_path), recogniser)
    call = ScriptedCall(
        label="audio",
        description=f"One call driven by speech recognition from {Path(audio_path).name}",
        utterances=tuple(text for _source, text in turns),
    )

    store = AppointmentStore(database, clinic)
    writer = SessionWriter(output, clinic)
    run = DemoRun(out_dir=output, db_path=database)
    try:
        manager = DialogueManager(clinic, store, RuleBasedNLU(), today=run_day)
        manager.run_script(list(call.utterances))
        manager.close()
        files = writer.write(manager.session, label=call.label)
        run.calls.append((call, manager.session, files))
        run.counts = store.counts_by_status()
    finally:
        store.close()

    if verbose:
        print("")
        print(f"=== audio: {audio_path} (model {recogniser.model_size})")
        caller_turns = [turn for turn in manager.session.turns if turn.speaker == "caller"]
        for (source, heard), turn in zip(turns, caller_turns):
            print(f"  {source:16} heard: {heard}")
            print(f"  {'':16} agent: {turn.state}")
        _print_call(call, manager.session, run.calls[0][2])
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
            print(
                f"  real booking   : none (call {manager.session.outcome}, "
                f"{manager.session.escalation_reason or 'no escalation reason'})"
            )

    (output / "audio-demo.json").write_text(
        json.dumps(
            {
                "audio": str(audio_path),
                "model": recogniser.model_size,
                "turns": [{"source": source, "heard": heard} for source, heard in turns],
                **run.as_dict(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return run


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
