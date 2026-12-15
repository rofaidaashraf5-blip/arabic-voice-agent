"""Write the three artefacts every call leaves behind.

* ``transcript.txt`` - the conversation, both languages, turn by turn
* ``state.json``     - the full machine state: slots, transitions, booking
* ``summary.md``     - a short readable account for a human
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from ..config import ClinicConfig
from ..models import CallSession


class SessionWriter:
    """Write one call's artefacts into a directory."""

    def __init__(self, out_dir: Path, config: ClinicConfig) -> None:
        self.out_dir = Path(out_dir)
        self.config = config

    def write(self, session: CallSession, label: str = "call") -> Dict[str, Path]:
        """Write transcript, state and summary, returning their paths."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"{label}-{session.session_id}" if label else session.session_id
        transcript_path = self.out_dir / f"{prefix}.transcript.txt"
        state_path = self.out_dir / f"{prefix}.state.json"
        summary_path = self.out_dir / f"{prefix}.summary.md"

        transcript_path.write_text(self._transcript(session), encoding="utf-8")
        state_path.write_text(
            json.dumps(session.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        summary_path.write_text(self._summary(session), encoding="utf-8")

        return {
            "transcript": transcript_path,
            "state": state_path,
            "summary": summary_path,
        }

    # -- renderers ---------------------------------------------------------

    def _transcript(self, session: CallSession) -> str:
        lines: List[str] = [
            "Call transcript",
            f"session   : {session.session_id}",
            f"started   : {session.started_at}",
            f"finished  : {session.ended_at or 'in progress'}",
            f"outcome   : {session.outcome}",
            "",
        ]
        for turn in session.turns:
            if turn.speaker == "caller":
                header = (
                    f"[{turn.turn:02d}] CALLER ({turn.state}) "
                    f"intent={turn.intent} confidence={turn.confidence}"
                )
                if turn.entities:
                    entities = " ".join(
                        f"{key}={value}" for key, value in sorted(turn.entities.items())
                    )
                    header += f" entities: {entities}"
                lines.append(header)
                lines.append(f"     AR: {turn.text_ar}")
            else:
                lines.append(f"[{turn.turn:02d}] AGENT  ({turn.state})")
                lines.append(f"     AR: {turn.text_ar}")
                lines.append(f"     EN: {turn.text_en}")
            lines.append("")

        lines.append("State transitions")
        for transition in session.transitions:
            detail = f" {transition.detail}" if transition.detail else ""
            lines.append(
                f"  turn {transition.turn:02d}: {transition.from_state} -> "
                f"{transition.to_state} ({transition.trigger}){detail}"
            )
        lines.append("")
        return "\n".join(lines)

    def _summary(self, session: CallSession) -> str:
        caller_turns = [turn for turn in session.turns if turn.speaker == "caller"]
        agent_turns = [turn for turn in session.turns if turn.speaker == "agent"]
        lines: List[str] = [
            "# Call summary",
            "",
            f"- Session: `{session.session_id}`",
            f"- Outcome: **{session.outcome}**",
            f"- Final state: `{session.final_state}`",
            f"- Turns: {len(session.turns)} ({len(caller_turns)} caller, {len(agent_turns)} agent)",
            f"- Clarifying questions asked: {session.clarification_count}",
            f"- Escalated to a human: {'yes' if session.escalated else 'no'}",
        ]
        if session.escalation_reason:
            lines.append(f"- Escalation reason: `{session.escalation_reason}`")
        lines.append("")

        if session.booking is not None:
            booking = session.booking
            service = self.config.service(booking.service)
            lines.extend(
                [
                    "## Booking",
                    "",
                    f"- Reference: `{booking.booking_id.upper()}`",
                    f"- When: {booking.slot_date} at {booking.slot_time}",
                    f"- Service: {service.name_ar} ({service.name_en})",
                    f"- Patient: {booking.patient_name}",
                    f"- Phone: {booking.phone}",
                    f"- Status: **{booking.status}**",
                    "",
                ]
            )
        else:
            lines.extend(["## Booking", "", "No booking was made on this call.", ""])

        if session.slots:
            lines.extend(
                ["## Collected slots", "", "| Slot | Value | Source |", "| --- | --- | --- |"]
            )
            for slot in session.slots.values():
                lines.append(f"| {slot.name.value} | {slot.value} | {slot.source} |")
            lines.append("")

        lines.extend(["## Dialogue path", ""])
        for transition in session.transitions:
            lines.append(
                f"- turn {transition.turn:02d}: `{transition.from_state}` -> "
                f"`{transition.to_state}` ({transition.trigger})"
            )
        lines.append("")
        return "\n".join(lines)
