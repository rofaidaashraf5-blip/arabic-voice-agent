"""The appointment store: availability, holds, double-booking and cancellation."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from voiceagent.booking.store import (
    AppointmentStore,
    BookingNotFound,
    InvalidBookingState,
    SlotUnavailable,
)
from voiceagent.config import ClinicConfig


class Clock:
    """A clock the test can move forward."""

    def __init__(self, moment: datetime) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment

    def advance(self, **kwargs: int) -> None:
        self.moment = self.moment + timedelta(**kwargs)


def test_a_working_day_has_sixteen_slots(store: AppointmentStore) -> None:
    assert len(store.available_slots(date(2026, 12, 16))) == 16


def test_a_closed_day_has_no_slots(store: AppointmentStore) -> None:
    assert store.available_slots(date(2026, 12, 18)) == []  # Friday


def test_slots_that_already_started_today_are_gone(
    tmp_path: Path, config: ClinicConfig
) -> None:
    afternoon = Clock(datetime(2026, 12, 15, 12, 0, 0))
    store = AppointmentStore(tmp_path / "today.db", config, now=afternoon)
    try:
        same_day = store.available_slots(date(2026, 12, 15))
        assert "09:00" not in same_day
        assert "12:00" not in same_day
        assert "12:30" in same_day
        assert "16:30" in same_day
    finally:
        store.close()


def test_a_hold_blocks_the_same_slot(store: AppointmentStore) -> None:
    store.hold("2026-12-16", "10:00", "general_checkup", "أحمد", "01012345678")
    with pytest.raises(SlotUnavailable):
        store.hold("2026-12-16", "10:00", "dental_cleaning", "سارة", "01098765432")


def test_a_confirmed_booking_blocks_the_same_slot(store: AppointmentStore) -> None:
    held = store.hold("2026-12-16", "10:00", "general_checkup", "أحمد", "01012345678")
    store.confirm(held.booking_id)
    assert "10:00" not in store.available_slots(date(2026, 12, 16))
    with pytest.raises(SlotUnavailable):
        store.hold("2026-12-16", "10:00", "general_checkup", "سارة", "01098765432")


def test_confirming_twice_is_refused(store: AppointmentStore) -> None:
    held = store.hold("2026-12-16", "10:00", "general_checkup", "أحمد", "01012345678")
    store.confirm(held.booking_id)
    with pytest.raises(InvalidBookingState):
        store.confirm(held.booking_id)


def test_cancelling_frees_the_slot(store: AppointmentStore) -> None:
    held = store.hold("2026-12-16", "10:00", "general_checkup", "أحمد", "01012345678")
    confirmed = store.confirm(held.booking_id)
    store.cancel(confirmed.booking_id)
    assert "10:00" in store.available_slots(date(2026, 12, 16))
    assert store.counts_by_status() == {"cancelled": 1}


def test_an_expired_hold_frees_the_slot(
    tmp_path: Path, config: ClinicConfig
) -> None:
    clock = Clock(datetime(2026, 12, 15, 8, 0, 0))
    store = AppointmentStore(tmp_path / "expiry.db", config, now=clock)
    try:
        store.hold("2026-12-16", "10:00", "general_checkup", "أحمد", "01012345678")
        assert "10:00" not in store.available_slots(date(2026, 12, 16))
        clock.advance(minutes=config.hold_minutes + 1)
        assert "10:00" in store.available_slots(date(2026, 12, 16))
        assert store.counts_by_status() == {"expired": 1}
    finally:
        store.close()


def test_find_active_by_phone(store: AppointmentStore) -> None:
    held = store.hold("2026-12-16", "10:00", "general_checkup", "أحمد", "01012345678")
    store.confirm(held.booking_id)
    found = store.find_active_by_phone("01012345678")
    assert [record.booking_id for record in found] == [held.booking_id]
    assert store.find_active_by_phone("01000000000") == []


def test_reschedule_moves_the_booking(store: AppointmentStore) -> None:
    held = store.hold("2026-12-16", "10:00", "general_checkup", "أحمد", "01012345678")
    store.confirm(held.booking_id)
    moved = store.reschedule(held.booking_id, "2026-12-17", "11:00")
    assert moved.slot_date == "2026-12-17"
    assert moved.slot_time == "11:00"
    assert "10:00" in store.available_slots(date(2026, 12, 16))


def test_reschedule_into_a_taken_slot_is_refused(store: AppointmentStore) -> None:
    first = store.hold("2026-12-16", "10:00", "general_checkup", "أحمد", "01012345678")
    store.confirm(first.booking_id)
    second = store.hold("2026-12-16", "11:00", "general_checkup", "سارة", "01098765432")
    store.confirm(second.booking_id)
    with pytest.raises(SlotUnavailable):
        store.reschedule(second.booking_id, "2026-12-16", "10:00")


def test_unknown_booking_id(store: AppointmentStore) -> None:
    with pytest.raises(BookingNotFound):
        store.get("does-not-exist")
