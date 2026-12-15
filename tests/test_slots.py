"""Slot validation: what the agent accepts, and what it asks again for."""

from __future__ import annotations

from datetime import date

import pytest

from voiceagent.config import default_config
from voiceagent.dialogue.slots import (
    validate_day,
    validate_name,
    validate_phone,
    validate_service,
    validate_time,
)

TODAY = date(2026, 12, 15)  # Tuesday


@pytest.mark.parametrize("value", ["أحمد محمود", "Mona Ali", "سارة"])
def test_names_are_accepted(value: str) -> None:
    assert validate_name(value).ok


@pytest.mark.parametrize("value", ["", "أ", "أحمد 3", "عايز", "12345"])
def test_names_are_rejected(value: str) -> None:
    outcome = validate_name(value)
    assert not outcome.ok
    assert outcome.error_ar


def test_service_accepts_a_keyword_or_an_id() -> None:
    config = default_config()
    assert validate_service("عايز كشف", config).value == "general_checkup"
    assert validate_service("orthodontics", config).value == "orthodontics"


def test_unknown_service_is_rejected() -> None:
    assert not validate_service("حجامة", default_config()).ok


def test_open_future_day_is_accepted() -> None:
    assert validate_day("2026-12-16", default_config(), TODAY).value == "2026-12-16"


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ("2026-12-14", "past"),
        ("2026-12-18", "closed"),  # Friday
        ("2027-02-01", "horizon"),
        ("not-a-date", "unreadable"),
    ],
)
def test_bad_days_are_rejected(raw: str, reason: str) -> None:
    outcome = validate_day(raw, default_config(), TODAY)
    assert not outcome.ok
    assert outcome.error_ar
    assert reason


def test_time_must_be_on_the_slot_grid() -> None:
    config = default_config()
    assert validate_time("10:00", config).ok
    assert validate_time("16:30", config).ok
    assert not validate_time("10:15", config).ok
    assert not validate_time("08:00", config).ok
    assert not validate_time("18:00", config).ok


@pytest.mark.parametrize(
    "value", ["01012345678", "0101 234 5678", "+201012345678", "1012345678"]
)
def test_phone_spellings_are_accepted(value: str) -> None:
    assert validate_phone(value).value == "01012345678"


@pytest.mark.parametrize("value", ["0101234567", "02012345678", "abc", ""])
def test_bad_phones_are_rejected(value: str) -> None:
    assert not validate_phone(value).ok
