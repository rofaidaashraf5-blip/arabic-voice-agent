"""Optional LLM understanding behind the same interface as the rule engine.

This provider is not required by anything: the agent runs, and every test runs,
with the rule engine and no key at all. It exists so a clinic that wants looser
phrasing support can swap the understanding layer without touching the dialogue,
the slot validators or the booking store.

It needs a network connection and an API key, and it is marked as such:
``requires_network = True``, ``is_available()`` is false without a key, and
:meth:`parse` raises :class:`MissingAPIKeyError` rather than silently falling
back to the rule engine.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import date
from typing import Any, Dict, Optional

from ..logging_config import get_logger
from ..models import Entities, Intent, NLUResult
from .base import NLUContext

LOGGER = get_logger("nlu.llm")

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_BASE_URL = "https://api.openai.com/v1"

SYSTEM_PROMPT = (
    "You are the understanding layer of an Arabic clinic booking voice agent. "
    "Read the caller's Egyptian Arabic utterance and return JSON with exactly "
    "these keys: intent, confidence, name, service, day, time, phone. "
    "intent is one of: book, reschedule, cancel, ask_hours, ask_price, human, "
    "affirm, deny, greeting, goodbye, provide_info, unknown. "
    "confidence is a number from 0 to 1. "
    "day must be an ISO date (YYYY-MM-DD) resolved against the given today, "
    "time must be 24 hour HH:MM, phone must be an Egyptian mobile as 01XXXXXXXXX. "
    "Use null for anything the caller did not say. Never invent a value."
)


class MissingAPIKeyError(RuntimeError):
    """Raised when the LLM provider is used without an API key."""


class LLMProvider:
    """Intent and entity extraction through a chat completions API."""

    name = "llm"
    requires_network = True

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: int = 20,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    @classmethod
    def from_env(cls, variable: str = "OPENAI_API_KEY") -> "LLMProvider":
        """Build the provider from an environment variable, if it is set."""
        return cls(api_key=os.environ.get(variable))

    def is_available(self) -> bool:
        """Whether an API key is configured."""
        return bool(self._api_key)

    def parse(self, text: str, context: NLUContext) -> NLUResult:
        """Ask the model to label one utterance, then validate its answer."""
        if not self._api_key:
            raise MissingAPIKeyError(
                "the llm provider needs an API key: set OPENAI_API_KEY, "
                "or use the default rule engine (NLU_PROVIDER=rules)"
            )

        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "today": context.today.isoformat(),
                            "state": context.current_state,
                            "pending_slot": context.pending_slot,
                            "utterance": text,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as error:
            raise ConnectionError(f"llm request failed: {error}") from error

        content = body["choices"][0]["message"]["content"]
        return self._to_result(json.loads(content), text)

    def _to_result(self, payload: Dict[str, Any], text: str) -> NLUResult:
        """Validate the model's JSON, refusing anything outside the schema."""
        raw_intent = str(payload.get("intent", "unknown")).strip().lower()
        try:
            intent = Intent(raw_intent)
        except ValueError:
            LOGGER.warning("model returned an unknown intent %r", raw_intent)
            intent = Intent.UNKNOWN

        try:
            confidence = float(payload.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = min(max(confidence, 0.0), 1.0)

        def clean(key: str) -> Optional[str]:
            value = payload.get(key)
            if value is None:
                return None
            text_value = str(value).strip()
            return text_value or None

        day = clean("day")
        if day is not None:
            try:
                date.fromisoformat(day)
            except ValueError:
                LOGGER.warning("model returned an unusable day %r", day)
                day = None

        return NLUResult(
            intent=intent,
            confidence=confidence,
            entities=Entities(
                name=clean("name"),
                service=clean("service"),
                day=day,
                time=clean("time"),
                phone=clean("phone"),
            ),
            matched_rules=[f"llm:{self.model}"],
            provider=self.name,
            raw_text=text,
        )
