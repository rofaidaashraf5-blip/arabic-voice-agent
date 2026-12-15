"""The dialogue end to end: booking, clarifying, correcting and cancelling."""

from __future__ import annotations

from datetime import date

import pytest

from voiceagent.booking.store import AppointmentStore
from voiceagent.demo import BOOKING_CALL, CANCELLATION_CALL
from voiceagent.dialogue.manager import DialogueManager, DialogueError
from voiceagent.dialogue.states import State

TODAY = date(2026, 12, 15)


def seed_booking(store: AppointmentStore, slot_time: str = "10:00") -> str:
    """Create one confirmed booking and return its id."""
    held = store.hold("2026-12-16", slot_time, "general_checkup", "أحمد محمود", "01012345678")
    return store.confirm(held.booking_id).booking_id


def test_a_full_call_books_an_appointment(
    manager: DialogueManager, store: AppointmentStore
) -> None:
    manager.run_script(list(BOOKING_CALL.utterances))
    manager.close()

    assert manager.session.outcome == "booked"
    booking = manager.session.booking
    assert booking is not None
    assert booking.status == "confirmed"
    assert booking.slot_date == "2026-12-16"
    assert booking.slot_time == "10:00"
    assert booking.service == "general_checkup"
    assert booking.patient_name == "أحمد محمود"
    assert store.get(booking.booking_id).status == "confirmed"
    assert manager.session.escalated is False
    assert manager.session.clarification_count == 0


def test_the_call_logs_every_state_change(manager: DialogueManager) -> None:
    manager.run_script(list(BOOKING_CALL.utterances))
    triggers = [transition.trigger for transition in manager.session.transitions]
    assert "call_started" in triggers
    assert "caller_wants_booking" in triggers
    assert "collected:name" in triggers
    assert "requested_slot_available" in triggers
    assert "booked" in triggers
    assert manager.session.transitions[-1].to_state == State.ENDED.value


def test_a_vague_name_is_clarified_then_accepted(manager: DialogueManager) -> None:
    manager.start()
    manager.handle("عايز أحجز ميعاد")
    assert manager.pending_slot is not None

    reply = manager.handle("؟؟")
    assert reply.expects_slot == "name"
    assert manager.session.clarification_count == 1

    manager.handle("اسمي أحمد محمود")
    assert manager.session.slots["name"].value == "أحمد محمود"
    assert manager.pending_slot is not None  # service is next


def test_an_invalid_phone_is_asked_again(manager: DialogueManager) -> None:
    manager.start()
    for utterance in ["عايز أحجز", "اسمي أحمد", "كشف", "بكرة", "الساعة 10"]:
        manager.handle(utterance)
    reply = manager.handle("0101234567")
    assert reply.expects_slot == "phone"
    assert manager.session.clarification_count == 1
    manager.handle("01012345678")
    assert manager.session.slots["phone"].value == "01012345678"


def test_a_closed_day_is_asked_again(manager: DialogueManager) -> None:
    manager.start()
    for utterance in ["عايز أحجز", "اسمي أحمد", "كشف"]:
        manager.handle(utterance)
    reply = manager.handle("الجمعة")
    assert "أجازة" in reply.text_ar
    assert manager.session.slots.get("day") is None


def test_a_taken_slot_gets_alternatives(
    manager: DialogueManager, store: AppointmentStore
) -> None:
    seed_booking(store, "10:00")
    manager.start()
    for utterance in ["عايز أحجز", "اسمي سارة", "كشف", "بكرة", "الساعة 10"]:
        manager.handle(utterance)

    reply = manager.handle("01098765432")
    assert reply.state == State.OFFER_SLOTS.value
    assert "محجوزة" in reply.text_ar

    manager.handle("تمام")
    manager.handle("تمام")
    booking = manager.session.booking
    assert booking is not None
    assert booking.slot_time != "10:00"


def test_opening_hours_and_price_do_not_change_the_state(manager: DialogueManager) -> None:
    manager.start()
    hours = manager.handle("مواعيد العمل إيه؟")
    assert hours.state == State.INTENT_DISCOVERY.value
    assert "9:00" in hours.text_ar

    price = manager.handle("الكشف بكام")
    assert price.state == State.INTENT_DISCOVERY.value
    assert "150" in price.text_ar

    booking = manager.handle("عايز أحجز")
    assert booking.state == State.COLLECT.value


def test_cancelling_a_booking(manager: DialogueManager, store: AppointmentStore) -> None:
    booking_id = seed_booking(store)
    manager.run_script(list(CANCELLATION_CALL.utterances))
    manager.close()

    assert manager.session.outcome == "cancelled"
    assert store.get(booking_id).status == "cancelled"
    assert "10:00" in store.available_slots(date(2026, 12, 16))


def test_cancelling_an_unknown_number_asks_again(manager: DialogueManager) -> None:
    manager.start()
    manager.handle("عايز ألغي حجزي")
    reply = manager.handle("01000000000")
    assert reply.expects_slot == "phone"
    assert manager.session.clarification_count == 1


def test_rescheduling_moves_the_appointment(
    manager: DialogueManager, store: AppointmentStore
) -> None:
    booking_id = seed_booking(store)
    manager.start()
    manager.handle("عايز أغير الميعاد")
    manager.handle("01012345678")
    manager.handle("بكرة")
    manager.handle("الساعة 11")
    manager.handle("تمام")
    manager.close()

    assert manager.session.outcome == "rescheduled"
    moved = store.get(booking_id)
    assert moved.slot_time == "11:00"
    assert "10:00" in store.available_slots(date(2026, 12, 16))


def test_a_finished_call_cannot_be_reopened(manager: DialogueManager) -> None:
    manager.run_script(list(BOOKING_CALL.utterances))
    with pytest.raises(DialogueError):
        manager.handle("تمام")


def test_illegal_transition_raises(manager: DialogueManager) -> None:
    manager.start()
    with pytest.raises(DialogueError):
        manager._transition(State.BOOKED, "test_illegal_edge")
