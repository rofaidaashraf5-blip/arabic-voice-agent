"""SQLite appointment store with real double-booking protection.

The guarantee does not live in Python: the table carries a partial unique index
over ``(slot_date, slot_time)`` for the active statuses, so two calls that race
for the same slot cannot both win. A booking is first *held* (a short lease),
then *confirmed*, and a hold that expires releases its slot again.
"""

from __future__ import annotations

import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence

from ..config import ClinicConfig
from ..logging_config import get_logger
from ..models import BookingRecord

LOGGER = get_logger("booking.store")

ACTIVE_STATUSES = ("held", "confirmed")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS appointments (
    booking_id      TEXT PRIMARY KEY,
    slot_date       TEXT NOT NULL,
    slot_time       TEXT NOT NULL,
    service         TEXT NOT NULL,
    patient_name    TEXT NOT NULL,
    phone           TEXT NOT NULL,
    status          TEXT NOT NULL
                    CHECK (status IN ('held', 'confirmed', 'cancelled', 'expired')),
    hold_expires_at TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_appointments_active_slot
    ON appointments (slot_date, slot_time)
    WHERE status IN ('held', 'confirmed');

CREATE INDEX IF NOT EXISTS idx_appointments_phone
    ON appointments (phone, status);
"""


class BookingError(Exception):
    """Base class for booking failures."""


class SlotUnavailable(BookingError):
    """The requested slot is already taken."""


class BookingNotFound(BookingError):
    """No appointment matches the requested reference."""


class InvalidBookingState(BookingError):
    """The appointment exists but is not in a state that allows this change."""


class AppointmentStore:
    """A small, transactional appointment store backed by SQLite."""

    def __init__(
        self,
        db_path: Path | str,
        config: ClinicConfig,
        now: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self.config = config
        self.db_path = Path(db_path)
        self._now: Callable[[], datetime] = now or datetime.now
        self._lock = threading.RLock()

        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Autocommit mode: transactions are opened explicitly by _transaction(), so an
        # inner purge can join the caller's transaction instead of starting its own.
        self._connection = sqlite3.connect(
            str(self.db_path), check_same_thread=False, isolation_level=None
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.executescript(_SCHEMA)
        self._connection.commit()

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._connection.close()

    def __enter__(self) -> "AppointmentStore":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    # -- reads -------------------------------------------------------------

    def available_slots(self, day: date, service: Optional[str] = None) -> List[str]:
        """Return the free ``HH:MM`` slots on ``day``, in order.

        Closed days return nothing, slots that already started today are
        skipped, and held or confirmed appointments are excluded. ``service`` is
        accepted for a future per-service capacity rule; today every service
        shares the same chair.
        """
        del service  # capacity is shared across services for now
        if not self.config.is_open_on(day.weekday()):
            return []

        with self._lock:
            self._purge_expired_holds()
            rows = self._connection.execute(
                "SELECT slot_time FROM appointments "
                "WHERE slot_date = ? AND status IN ('held', 'confirmed')",
                (day.isoformat(),),
            ).fetchall()
        taken = {row["slot_time"] for row in rows}

        now = self._now()
        free: List[str] = []
        for slot in self.config.slot_times():
            if slot in taken:
                continue
            if day == now.date():
                hour, minute = (int(part) for part in slot.split(":"))
                if (hour, minute) <= (now.hour, now.minute):
                    continue
            free.append(slot)
        return free

    def get(self, booking_id: str) -> BookingRecord:
        """Return one appointment or raise :class:`BookingNotFound`."""
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM appointments WHERE booking_id = ?", (booking_id,)
            ).fetchone()
        if row is None:
            raise BookingNotFound(f"no appointment with id {booking_id}")
        return self._to_record(row)

    def find_active_by_phone(self, phone: str) -> List[BookingRecord]:
        """Return the active appointments booked on this phone number."""
        with self._lock:
            self._purge_expired_holds()
            rows = self._connection.execute(
                "SELECT * FROM appointments WHERE phone = ? "
                "AND status IN ('held', 'confirmed') "
                "ORDER BY slot_date, slot_time",
                (phone,),
            ).fetchall()
        return [self._to_record(row) for row in rows]

    def list_appointments(self, status: Optional[str] = None) -> List[BookingRecord]:
        """Return every appointment, optionally filtered by status."""
        query = "SELECT * FROM appointments"
        params: Sequence[str] = ()
        if status is not None:
            query += " WHERE status = ?"
            params = (status,)
        query += " ORDER BY slot_date, slot_time"
        with self._lock:
            rows = self._connection.execute(query, params).fetchall()
        return [self._to_record(row) for row in rows]

    def counts_by_status(self) -> Dict[str, int]:
        """Return how many appointments exist in each status."""
        with self._lock:
            rows = self._connection.execute(
                "SELECT status, COUNT(*) AS total FROM appointments GROUP BY status"
            ).fetchall()
        return {row["status"]: int(row["total"]) for row in rows}

    # -- writes ------------------------------------------------------------

    def hold(
        self,
        slot_date: str,
        slot_time: str,
        service: str,
        patient_name: str,
        phone: str,
    ) -> BookingRecord:
        """Reserve a slot for a few minutes while the caller confirms.

        Raises:
            SlotUnavailable: when the slot is already held or confirmed.
        """
        now = self._now()
        booking_id = uuid.uuid4().hex[:12]
        with self._lock, self._transaction():
            self._purge_expired_holds()
            try:
                self._connection.execute(
                    "INSERT INTO appointments (booking_id, slot_date, slot_time, service, "
                    "patient_name, phone, status, hold_expires_at, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, 'held', ?, ?, ?)",
                    (
                        booking_id,
                        slot_date,
                        slot_time,
                        service,
                        patient_name,
                        phone,
                        (now + timedelta(minutes=self.config.hold_minutes)).isoformat(
                            timespec="seconds"
                        ),
                        now.isoformat(timespec="seconds"),
                        now.isoformat(timespec="seconds"),
                    ),
                )
            except sqlite3.IntegrityError as error:
                raise SlotUnavailable(
                    f"slot {slot_date} {slot_time} is already taken"
                ) from error
        LOGGER.info("held slot %s %s for %s", slot_date, slot_time, booking_id)
        return self.get(booking_id)

    def confirm(self, booking_id: str) -> BookingRecord:
        """Turn a live hold into a confirmed appointment."""
        now = self._now()
        with self._lock, self._transaction():
            self._purge_expired_holds()
            record = self.get(booking_id)
            if record.status != "held":
                raise InvalidBookingState(
                    f"appointment {booking_id} is {record.status}, not held"
                )
            self._connection.execute(
                "UPDATE appointments SET status = 'confirmed', hold_expires_at = NULL, "
                "updated_at = ? WHERE booking_id = ?",
                (now.isoformat(timespec="seconds"), booking_id),
            )
        LOGGER.info("confirmed appointment %s", booking_id)
        return self.get(booking_id)

    def cancel(self, booking_id: str) -> BookingRecord:
        """Cancel an appointment, which releases its slot immediately."""
        now = self._now()
        with self._lock, self._transaction():
            record = self.get(booking_id)
            if record.status not in ACTIVE_STATUSES:
                raise InvalidBookingState(
                    f"appointment {booking_id} is {record.status}, cannot cancel"
                )
            self._connection.execute(
                "UPDATE appointments SET status = 'cancelled', hold_expires_at = NULL, "
                "updated_at = ? WHERE booking_id = ?",
                (now.isoformat(timespec="seconds"), booking_id),
            )
        LOGGER.info("cancelled appointment %s", booking_id)
        return self.get(booking_id)

    def reschedule(self, booking_id: str, slot_date: str, slot_time: str) -> BookingRecord:
        """Move an appointment to another free slot."""
        now = self._now()
        with self._lock, self._transaction():
            self._purge_expired_holds()
            record = self.get(booking_id)
            if record.status not in ACTIVE_STATUSES:
                raise InvalidBookingState(
                    f"appointment {booking_id} is {record.status}, cannot reschedule"
                )
            try:
                self._connection.execute(
                    "UPDATE appointments SET slot_date = ?, slot_time = ?, updated_at = ? "
                    "WHERE booking_id = ?",
                    (slot_date, slot_time, now.isoformat(timespec="seconds"), booking_id),
                )
            except sqlite3.IntegrityError as error:
                raise SlotUnavailable(
                    f"slot {slot_date} {slot_time} is already taken"
                ) from error
        LOGGER.info("rescheduled appointment %s to %s %s", booking_id, slot_date, slot_time)
        return self.get(booking_id)

    # -- internals ---------------------------------------------------------

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        """Run a block in an immediate transaction, rolling back on error."""
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._connection.rollback()
            raise
        self._connection.commit()

    def _purge_expired_holds(self) -> None:
        """Mark holds whose lease ran out as expired so their slot frees up."""
        now = self._now().isoformat(timespec="seconds")
        with self._lock:
            cursor = self._connection.execute(
                "UPDATE appointments SET status = 'expired', hold_expires_at = NULL, "
                "updated_at = ? WHERE status = 'held' AND hold_expires_at IS NOT NULL "
                "AND hold_expires_at < ?",
                (now, now),
            )
            if cursor.rowcount:
                LOGGER.info("expired %d stale hold(s)", cursor.rowcount)

    @staticmethod
    def _to_record(row: sqlite3.Row) -> BookingRecord:
        return BookingRecord(
            booking_id=row["booking_id"],
            slot_date=row["slot_date"],
            slot_time=row["slot_time"],
            service=row["service"],
            patient_name=row["patient_name"],
            phone=row["phone"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            hold_expires_at=row["hold_expires_at"],
        )
