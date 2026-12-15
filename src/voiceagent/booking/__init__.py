"""Appointment storage and availability."""

from __future__ import annotations

from .store import (
    AppointmentStore,
    BookingError,
    BookingNotFound,
    InvalidBookingState,
    SlotUnavailable,
)

__all__ = [
    "AppointmentStore",
    "BookingError",
    "BookingNotFound",
    "InvalidBookingState",
    "SlotUnavailable",
]
