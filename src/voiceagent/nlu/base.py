"""The understanding interface every provider implements."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional, Protocol, runtime_checkable

from ..config import ClinicConfig
from ..models import NLUResult


@dataclass(frozen=True)
class NLUContext:
    """What a provider may look at besides the caller's words.

    ``today`` is injected instead of read from the clock so relative dates
    ("بكرة", "يوم الخميس") are reproducible in tests.
    """

    today: date
    config: ClinicConfig
    pending_slot: Optional[str] = None
    current_state: str = "INTENT_DISCOVERY"


@runtime_checkable
class NLUProvider(Protocol):
    """Turn one caller utterance into an intent plus entities."""

    name: str
    requires_network: bool

    def parse(self, text: str, context: NLUContext) -> NLUResult:
        """Return the understanding of ``text`` in this call context."""
        ...
