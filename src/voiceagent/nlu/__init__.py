"""Caller understanding: text in, intent plus entities out."""

from __future__ import annotations

from typing import Union

from .base import NLUContext, NLUProvider
from .llm import LLMProvider, MissingAPIKeyError
from .rules import RuleBasedNLU


def build_nlu(name: str = "rules") -> Union[RuleBasedNLU, LLMProvider]:
    """Build an understanding provider by name.

    ``rules`` is the default and needs nothing. ``llm`` needs an API key and a
    network connection; it is never selected implicitly.
    """
    key = name.strip().lower()
    if key == "rules":
        return RuleBasedNLU()
    if key == "llm":
        return LLMProvider.from_env()
    raise ValueError(f"unknown nlu provider {name!r}; pick 'rules' or 'llm'")


__all__ = [
    "LLMProvider",
    "MissingAPIKeyError",
    "NLUContext",
    "NLUProvider",
    "RuleBasedNLU",
    "build_nlu",
]
