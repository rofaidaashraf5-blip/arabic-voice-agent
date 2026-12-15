"""Shared fixtures: a fixed clinic, a fixed clock and an isolated database."""

from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from voiceagent.booking.store import AppointmentStore  # noqa: E402
from voiceagent.config import ClinicConfig, default_config  # noqa: E402
from voiceagent.dialogue.manager import DialogueManager  # noqa: E402
from voiceagent.nlu.rules import RuleBasedNLU  # noqa: E402

TODAY = date(2026, 12, 15)  # a Tuesday
NOW = datetime(2026, 12, 15, 8, 0, 0)


@pytest.fixture()
def config() -> ClinicConfig:
    """The demo clinic configuration."""
    return default_config()


@pytest.fixture()
def store(tmp_path: Path, config: ClinicConfig) -> AppointmentStore:
    """A store on a throwaway database, with a frozen clock."""
    appointment_store = AppointmentStore(
        tmp_path / "appointments.db", config, now=lambda: NOW
    )
    yield appointment_store
    appointment_store.close()


@pytest.fixture()
def manager(store: AppointmentStore, config: ClinicConfig) -> DialogueManager:
    """A dialogue manager wired to the test store and a frozen clock."""
    return DialogueManager(
        config, store, RuleBasedNLU(), today=TODAY, clock=lambda: NOW
    )
