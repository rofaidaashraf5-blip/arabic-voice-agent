"""Handing the call to a human: on request, and when the caller stays unclear."""

from __future__ import annotations

from voiceagent.booking.store import AppointmentStore
from voiceagent.dialogue.manager import DialogueManager


def test_asking_for_a_person_escalates_immediately(
    manager: DialogueManager, store: AppointmentStore
) -> None:
    manager.start()
    reply = manager.handle("عايز أتكلم مع حد من العيادة")

    assert reply.escalated is True
    assert manager.session.escalated is True
    assert manager.session.escalation_reason == "caller_asked_for_human"
    assert manager.session.final_state == "ESCALATED"
    assert manager.session.outcome == "escalated"
    assert store.counts_by_status() == {}


def test_staying_unclear_escalates_after_the_clarification_limit(
    manager: DialogueManager, store: AppointmentStore
) -> None:
    manager.start()
    replies = [manager.handle("مممم") for _ in range(manager.config.max_clarifications + 1)]

    assert all(not reply.escalated for reply in replies[:-1])
    assert replies[-1].escalated is True
    assert manager.session.escalation_reason == "too_many_clarifications"
    assert manager.session.clarification_count > manager.config.max_clarifications
    assert store.counts_by_status() == {}


def test_repeated_bad_slot_answers_escalate(manager: DialogueManager) -> None:
    manager.start()
    manager.handle("عايز أحجز")
    replies = [manager.handle("؟") for _ in range(manager.config.max_clarifications + 1)]

    assert replies[-1].escalated is True
    assert manager.session.escalation_reason == "repeated_invalid_slot"


def test_an_escalated_call_cannot_be_reopened(manager: DialogueManager) -> None:
    import pytest

    manager.start()
    manager.handle("حولني لموظف")
    with pytest.raises(Exception):
        manager.handle("تمام")
