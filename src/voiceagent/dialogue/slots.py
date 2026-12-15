"""Slot definitions and validation.

Every slot has one validator that returns a :class:`SlotValidation`. The
dialogue never stores a raw caller string: a value reaches the booking store
only after its validator accepted it, which is why an invalid phone number or a
closed day turns into a clarifying question instead of a broken appointment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Dict, Optional, Tuple

from ..config import ClinicConfig
from ..models import SlotName
from ..nlu.rules import normalize_msisdn

_NAME_PATTERN = re.compile(r"^[A-Za-z\u0621-\u064a][A-Za-z\u0621-\u064a\s'.-]{1,39}$")
_NOT_A_NAME = frozenset(
    {
        "عايز",
        "عايزه",
        "عاوز",
        "محتاج",
        "ممكن",
        "بس",
        "مش",
        "لا",
        "ايوه",
        "تمام",
        "ماشي",
        "لو",
        "سمحت",
        "من",
        "فضلك",
        "حجز",
        "ميعاد",
        "كشف",
        "مش",
        "ايه",
        "ممم",
        "مممم",
    }
)

SLOT_QUESTIONS: Dict[SlotName, Tuple[str, str]] = {
    SlotName.NAME: ("اسمك إيه من فضلك؟", "What name should I put on the booking?"),
    SlotName.SERVICE: (
        "تحب تحجز إيه؟ عندنا كشف عام، تنظيف، حشو، تقويم، خلع، وأشعة.",
        "Which service do you need? We have a check-up, cleaning, filling, orthodontics, extraction and x-ray.",
    ),
    SlotName.DAY: ("تحب يوم إيه؟", "Which day suits you?"),
    SlotName.TIME: ("الساعة كام تحب؟", "What time would you like?"),
    SlotName.PHONE: (
        "ممكن رقم الموبايل للتواصل؟",
        "What mobile number can the clinic reach you on?",
    ),
}

SLOT_LABELS: Dict[SlotName, Tuple[str, str]] = {
    SlotName.NAME: ("الاسم", "name"),
    SlotName.SERVICE: ("الخدمة", "service"),
    SlotName.DAY: ("اليوم", "day"),
    SlotName.TIME: ("الساعة", "time"),
    SlotName.PHONE: ("الموبايل", "phone"),
}


@dataclass(frozen=True)
class SlotValidation:
    """The result of validating one slot value."""

    ok: bool
    value: Optional[str] = None
    error_ar: str = ""
    error_en: str = ""

    @classmethod
    def accepted(cls, value: str) -> "SlotValidation":
        """Build a passing result."""
        return cls(ok=True, value=value)

    @classmethod
    def rejected(cls, error_ar: str, error_en: str) -> "SlotValidation":
        """Build a failing result with a spoken explanation."""
        return cls(ok=False, error_ar=error_ar, error_en=error_en)


def validate_name(raw: str) -> SlotValidation:
    """Accept a human-looking name of at least two letters."""
    value = " ".join(raw.split())
    if len(value) < 2:
        return SlotValidation.rejected(
            "الاسم قصير أوي، ممكن تقولي اسمك بالكامل؟",
            "That name is too short, could you give me your full name?",
        )
    if not _NAME_PATTERN.match(value):
        return SlotValidation.rejected(
            "معلش، الاسم مش واضح. ممكن تكرره من غير أرقام؟",
            "Sorry, I could not read that name. Could you repeat it without digits?",
        )
    if any(word in _NOT_A_NAME for word in value.split()):
        return SlotValidation.rejected(
            "معلش، محتاج اسمك الحقيقي علشان أسجله.",
            "Sorry, I need your actual name for the booking.",
        )
    return SlotValidation.accepted(value)


def validate_service(raw: str, config: ClinicConfig) -> SlotValidation:
    """Accept a service id, its Arabic name, or one of its keywords."""
    candidate = raw.strip()
    for service in config.services:
        if candidate == service.service_id or candidate == service.name_ar:
            return SlotValidation.accepted(service.service_id)
    for service in config.services:
        for keyword in service.keywords:
            if keyword in candidate:
                return SlotValidation.accepted(service.service_id)
    names = "، ".join(service.name_ar for service in config.services)
    return SlotValidation.rejected(
        f"معلش، الخدمة دي مش عندنا. الخدمات المتاحة: {names}.",
        "Sorry, we do not offer that. Available services: "
        + ", ".join(service.name_en for service in config.services)
        + ".",
    )


def validate_day(raw: str, config: ClinicConfig, today: date) -> SlotValidation:
    """Accept a future, open day inside the booking horizon."""
    try:
        day = date.fromisoformat(raw)
    except ValueError:
        return SlotValidation.rejected(
            "معلش، مش فاهم اليوم. ممكن تقولي اليوم بالاسم أو التاريخ؟",
            "Sorry, I did not catch the day. Could you say the day or the date?",
        )
    if day < today:
        return SlotValidation.rejected(
            "التاريخ ده فات. تحب تحجز في يوم جاي؟",
            "That date has passed. Would you like a day from today onwards?",
        )
    if (day - today).days > config.booking_horizon_days:
        return SlotValidation.rejected(
            f"أقدر أحجز لحد {config.booking_horizon_days} يوم قدام بس. تحب يوم أقرب؟",
            f"I can only book up to {config.booking_horizon_days} days ahead. A nearer day?",
        )
    if not config.is_open_on(day.weekday()):
        return SlotValidation.rejected(
            "العيادة أجازة اليوم ده. تحب يوم تاني؟",
            "The clinic is closed that day. Would you like another day?",
        )
    return SlotValidation.accepted(day.isoformat())


def validate_time(raw: str, config: ClinicConfig) -> SlotValidation:
    """Accept a slot start time that the clinic actually works."""
    match = re.fullmatch(r"(\d{1,2}):(\d{2})", raw.strip())
    if match is None:
        return SlotValidation.rejected(
            "معلش، الساعة مش واضحة. ممكن تقولي الساعة كام؟",
            "Sorry, I did not catch the time. What time would you like?",
        )
    hour, minute = int(match.group(1)), int(match.group(2))
    candidate = f"{hour:02d}:{minute:02d}"
    if candidate in config.slot_times():
        return SlotValidation.accepted(candidate)
    return SlotValidation.rejected(
        "المواعيد من {open}:00 لـ {close}:00 وكل نص ساعة. تحب الساعة كام؟".format(
            open=config.open_hour, close=config.close_hour
        ),
        f"Appointments run every {config.slot_minutes} minutes from "
        f"{config.open_hour:02d}:00 to {config.close_hour:02d}:00. What time suits you?",
    )


def validate_phone(raw: str) -> SlotValidation:
    """Accept an Egyptian mobile number in any common spelling."""
    value = normalize_msisdn(raw)
    if value is None:
        return SlotValidation.rejected(
            "الرقم مش مظبوط، محتاج رقم موبايل مصري 11 رقم يبدأ بـ 01.",
            "That number does not look right: I need an 11 digit Egyptian mobile starting 01.",
        )
    return SlotValidation.accepted(value)


def validate_slot(
    slot: SlotName,
    raw: str,
    config: ClinicConfig,
    today: date,
) -> SlotValidation:
    """Validate ``raw`` for ``slot`` using that slot's rule."""
    if slot is SlotName.NAME:
        return validate_name(raw)
    if slot is SlotName.SERVICE:
        return validate_service(raw, config)
    if slot is SlotName.DAY:
        return validate_day(raw, config, today)
    if slot is SlotName.TIME:
        return validate_time(raw, config)
    if slot is SlotName.PHONE:
        return validate_phone(raw)
    raise ValueError(f"unknown slot: {slot}")
