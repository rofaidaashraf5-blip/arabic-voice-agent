"""Small bilingual formatters for the sentences the agent speaks."""

from __future__ import annotations

from datetime import date
from typing import List

_WEEKDAY_AR = (
    "الاثنين",
    "الثلاثاء",
    "الأربعاء",
    "الخميس",
    "الجمعة",
    "السبت",
    "الأحد",
)

_WEEKDAY_EN = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def format_day_ar(iso_day: str) -> str:
    """Render ``2026-12-16`` as ``الأربعاء 16/12``."""
    day = date.fromisoformat(iso_day)
    return f"{_WEEKDAY_AR[day.weekday()]} {day.day}/{day.month}"


def format_day_en(iso_day: str) -> str:
    """Render ``2026-12-16`` as ``Wednesday 16/12``."""
    day = date.fromisoformat(iso_day)
    return f"{_WEEKDAY_EN[day.weekday()]} {day.day}/{day.month}"


def format_time_ar(hhmm: str) -> str:
    """Render ``15:30`` as ``3:30 بعد الظهر``."""
    hour, minute = (int(part) for part in hhmm.split(":"))
    suffix = "الصبح" if hour < 12 else "بعد الظهر"
    if hour > 12:
        display_hour = hour - 12
    elif hour == 0:
        display_hour = 12
    else:
        display_hour = hour
    return f"{display_hour}:{minute:02d} {suffix}"


def format_time_en(hhmm: str) -> str:
    """Render a time as its plain 24 hour form."""
    return hhmm


def format_slot_list_ar(times: List[str]) -> str:
    """Render a list of times as an Arabic enumeration."""
    return "، ".join(format_time_ar(value) for value in times)


def format_slot_list_en(times: List[str]) -> str:
    """Render a list of times as an English enumeration."""
    return ", ".join(times)


def format_phone(phone: str) -> str:
    """Render ``01012345678`` as ``0101 234 5678`` for the readback."""
    if len(phone) != 11:
        return phone
    return f"{phone[:4]} {phone[4:7]} {phone[7:]}"
