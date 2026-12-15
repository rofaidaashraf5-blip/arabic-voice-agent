"""Typed records shared by the whole agent.

Every object the dialogue produces is a plain dataclass so a call can be
serialised to JSON and inspected after the fact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class Intent(str, Enum):
    """What the caller wants in this turn."""

    BOOK = "book"
    RESCHEDULE = "reschedule"
    CANCEL = "cancel"
    ASK_HOURS = "ask_hours"
    ASK_PRICE = "ask_price"
    HUMAN = "human"
    AFFIRM = "affirm"
    DENY = "deny"
    GREETING = "greeting"
    GOODBYE = "goodbye"
    PROVIDE_INFO = "provide_info"
    UNKNOWN = "unknown"


class SlotName(str, Enum):
    """The slots the dialogue collects before it can book."""

    NAME = "name"
    SERVICE = "service"
    DAY = "day"
    TIME = "time"
    PHONE = "phone"


@dataclass
class Entities:
    """Everything the caller told us in one turn.

    ``day`` is an ISO date string, ``time`` is ``HH:MM``, ``phone`` is an
    eleven-digit Egyptian mobile number.
    """

    name: Optional[str] = None
    service: Optional[str] = None
    day: Optional[str] = None
    time: Optional[str] = None
    phone: Optional[str] = None

    def as_dict(self) -> Dict[str, Optional[str]]:
        """Return only the entities that were actually found."""
        return {
            key: value
            for key, value in {
                "name": self.name,
                "service": self.service,
                "day": self.day,
                "time": self.time,
                "phone": self.phone,
            }.items()
            if value is not None
        }

    def is_empty(self) -> bool:
        """Whether no entity was extracted from the turn."""
        return not self.as_dict()


@dataclass
class NLUResult:
    """The understanding layer's answer for one caller turn."""

    intent: Intent
    confidence: float
    entities: Entities = field(default_factory=Entities)
    matched_rules: List[str] = field(default_factory=list)
    provider: str = "rules"
    raw_text: str = ""

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly view of the result."""
        return {
            "intent": self.intent.value,
            "confidence": round(self.confidence, 3),
            "entities": self.entities.as_dict(),
            "matched_rules": list(self.matched_rules),
            "provider": self.provider,
        }


@dataclass
class SlotValue:
    """One collected slot, with where it came from and what it means."""

    name: SlotName
    value: str
    source: str
    validated: bool = True

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly view of the slot."""
        return {
            "name": self.name.value,
            "value": self.value,
            "source": self.source,
            "validated": self.validated,
        }


@dataclass
class BookingRecord:
    """A row of the appointments table, as the agent sees it."""

    booking_id: str
    slot_date: str
    slot_time: str
    service: str
    patient_name: str
    phone: str
    status: str
    created_at: str
    updated_at: str
    hold_expires_at: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly view of the booking."""
        return {
            "booking_id": self.booking_id,
            "slot_date": self.slot_date,
            "slot_time": self.slot_time,
            "service": self.service,
            "patient_name": self.patient_name,
            "phone": self.phone,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "hold_expires_at": self.hold_expires_at,
        }


@dataclass
class Transition:
    """One recorded state machine edge."""

    turn: int
    from_state: str
    to_state: str
    trigger: str
    detail: str = ""

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly view of the transition."""
        return {
            "turn": self.turn,
            "from_state": self.from_state,
            "to_state": self.to_state,
            "trigger": self.trigger,
            "detail": self.detail,
        }


@dataclass
class TurnRecord:
    """One line of the call transcript, with the understanding attached."""

    turn: int
    speaker: str
    text_ar: str
    text_en: str
    state: str
    intent: Optional[str] = None
    confidence: Optional[float] = None
    entities: Dict[str, Optional[str]] = field(default_factory=dict)
    matched_rules: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly view of the turn."""
        return {
            "turn": self.turn,
            "speaker": self.speaker,
            "text_ar": self.text_ar,
            "text_en": self.text_en,
            "state": self.state,
            "intent": self.intent,
            "confidence": None if self.confidence is None else round(self.confidence, 3),
            "entities": dict(self.entities),
            "matched_rules": list(self.matched_rules),
        }


@dataclass
class AgentTurn:
    """What the agent says back, and what it is waiting for."""

    text_ar: str
    text_en: str
    state: str
    expects_slot: Optional[str] = None
    booking: Optional[BookingRecord] = None
    escalated: bool = False


@dataclass
class CallSession:
    """The full, inspectable record of one phone call."""

    session_id: str
    started_at: str
    ended_at: Optional[str] = None
    final_state: str = "GREETING"
    outcome: str = "in_progress"
    escalated: bool = False
    escalation_reason: Optional[str] = None
    slots: Dict[str, SlotValue] = field(default_factory=dict)
    booking: Optional[BookingRecord] = None
    turns: List[TurnRecord] = field(default_factory=list)
    transitions: List[Transition] = field(default_factory=list)
    clarification_count: int = 0

    def as_dict(self) -> Dict[str, Any]:
        """Return the JSON record written for every call."""
        return {
            "session_id": self.session_id,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "final_state": self.final_state,
            "outcome": self.outcome,
            "escalated": self.escalated,
            "escalation_reason": self.escalation_reason,
            "clarification_count": self.clarification_count,
            "slots": {name: slot.as_dict() for name, slot in self.slots.items()},
            "booking": None if self.booking is None else self.booking.as_dict(),
            "turns": [turn.as_dict() for turn in self.turns],
            "transitions": [transition.as_dict() for transition in self.transitions],
        }
