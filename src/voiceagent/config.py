"""Clinic configuration: services, opening hours, booking rules.

A clinic is described entirely by data, so the dialogue, the slot validators and
the booking store never hard-code hours, prices or services.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class Service:
    """A bookable service.

    ``keywords`` are matched against normalised Arabic text, so they are written
    without hamza or ta-marbuta (``استشاره`` rather than ``استشارة``).
    """

    service_id: str
    name_ar: str
    name_en: str
    price_egp: int
    keywords: Tuple[str, ...]


DEFAULT_SERVICES: Tuple[Service, ...] = (
    Service(
        service_id="general_checkup",
        name_ar="كشف عام",
        name_en="general check-up",
        price_egp=150,
        keywords=("كشف", "فحص", "استشاره", "معاينه", "checkup"),
    ),
    Service(
        service_id="dental_cleaning",
        name_ar="تنظيف أسنان",
        name_en="dental cleaning",
        price_egp=400,
        keywords=("تنظيف", "جير", "cleaning"),
    ),
    Service(
        service_id="filling",
        name_ar="حشو",
        name_en="filling",
        price_egp=600,
        keywords=("حشو", "حشوه", "filling"),
    ),
    Service(
        service_id="orthodontics",
        name_ar="تقويم",
        name_en="orthodontics",
        price_egp=900,
        keywords=("تقويم", "braces", "orthodontics"),
    ),
    Service(
        service_id="extraction",
        name_ar="خلع ضرس",
        name_en="tooth extraction",
        price_egp=350,
        keywords=("خلع", "قلع", "extraction"),
    ),
    Service(
        service_id="xray",
        name_ar="أشعة",
        name_en="x-ray",
        price_egp=200,
        keywords=("اشعه", "رسم", "xray"),
    ),
)


@dataclass(frozen=True)
class ClinicConfig:
    """Everything the agent needs to know about one clinic."""

    clinic_name_ar: str = "عيادة النور"
    clinic_name_en: str = "Al-Nour Clinic"
    timezone: str = "Africa/Cairo"
    open_hour: int = 9
    close_hour: int = 17
    slot_minutes: int = 30
    # Monday is 0, matching ``datetime.date.weekday``. Friday is the clinic's day off.
    closed_weekdays: Tuple[int, ...] = (4,)
    booking_horizon_days: int = 14
    hold_minutes: int = 10
    max_clarifications: int = 2
    nlu_confidence_threshold: float = 0.60
    max_offered_slots: int = 3
    services: Tuple[Service, ...] = DEFAULT_SERVICES

    def service(self, service_id: str) -> Service:
        """Return the service with this id, raising ``KeyError`` when unknown."""
        for service in self.services:
            if service.service_id == service_id:
                return service
        raise KeyError(f"unknown service id: {service_id}")

    def service_by_name(self, name_ar: str) -> Service:
        """Return the service whose Arabic name matches, raising ``KeyError``."""
        for service in self.services:
            if service.name_ar == name_ar:
                return service
        raise KeyError(f"unknown service name: {name_ar}")

    def slot_times(self) -> List[str]:
        """Return every slot start time of a working day as ``HH:MM`` strings."""
        times: List[str] = []
        minutes = self.open_hour * 60
        close = self.close_hour * 60
        while minutes < close:
            times.append(f"{minutes // 60:02d}:{minutes % 60:02d}")
            minutes += self.slot_minutes
        return times

    def is_open_on(self, weekday: int) -> bool:
        """Whether the clinic works on this ``date.weekday()`` value."""
        return weekday not in self.closed_weekdays

    def working_hours_ar(self) -> str:
        """A short Arabic sentence describing the opening hours."""
        days = "من السبت للخميس" if self.closed_weekdays == (4,) else "أيام العمل"
        return (
            f"{days}، من {self.open_hour}:00 الصبح لـ {self.close_hour}:00، "
            f"والجمعة أجازة"
        )

    def working_hours_en(self) -> str:
        """A short English sentence describing the opening hours."""
        return (
            f"Saturday to Thursday, {self.open_hour:02d}:00 to {self.close_hour:02d}:00; "
            "closed on Friday"
        )

    def price_list_ar(self) -> str:
        """An Arabic price list built from the configured services."""
        parts = [f"{service.name_ar} {service.price_egp} جنيه" for service in self.services]
        return "، ".join(parts)

    def price_list_en(self) -> str:
        """An English price list built from the configured services."""
        return ", ".join(
            f"{service.name_en} {service.price_egp} EGP" for service in self.services
        )

    def with_services(self, services: Sequence[Service]) -> "ClinicConfig":
        """Return a copy of this configuration with a different service catalogue."""
        return replace(self, services=tuple(services))


def load_config(path: Path) -> ClinicConfig:
    """Load a clinic configuration from a JSON file.

    The file may override any field of :class:`ClinicConfig`. ``services`` is a
    list of objects with ``service_id``, ``name_ar``, ``name_en``, ``price_egp``
    and ``keywords``.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    services_payload = payload.pop("services", None)
    config = ClinicConfig(**payload)
    if services_payload is None:
        return config
    services = tuple(
        Service(
            service_id=item["service_id"],
            name_ar=item["name_ar"],
            name_en=item["name_en"],
            price_egp=int(item["price_egp"]),
            keywords=tuple(item.get("keywords", ())),
        )
        for item in services_payload
    )
    return config.with_services(services)


def default_config() -> ClinicConfig:
    """Return the demo clinic configuration."""
    return ClinicConfig()
