"""The dialogue states and the transitions between them.

The machine is deliberately small and fully enumerated: any edge not listed in
``ALLOWED_TRANSITIONS`` raises, so a bug in the dialogue shows up as a failed
call rather than as a plausible-sounding conversation that went somewhere
unexpected.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, FrozenSet, Optional


class State(str, Enum):
    """Every state a call can be in."""

    GREETING = "GREETING"
    INTENT_DISCOVERY = "INTENT_DISCOVERY"
    COLLECT = "COLLECT"
    OFFER_SLOTS = "OFFER_SLOTS"
    CONFIRM = "CONFIRM"
    BOOKED = "BOOKED"
    CANCEL_LOOKUP = "CANCEL_LOOKUP"
    CANCEL_CONFIRM = "CANCEL_CONFIRM"
    RESCHEDULE_LOOKUP = "RESCHEDULE_LOOKUP"
    INFO_ANSWER = "INFO_ANSWER"
    ESCALATED = "ESCALATED"
    ENDED = "ENDED"


TERMINAL_STATES: FrozenSet[State] = frozenset({State.ESCALATED, State.ENDED})

ALLOWED_TRANSITIONS: Dict[State, FrozenSet[State]] = {
    State.GREETING: frozenset({State.INTENT_DISCOVERY}),
    State.INTENT_DISCOVERY: frozenset(
        {
            State.INTENT_DISCOVERY,
            State.COLLECT,
            State.CANCEL_LOOKUP,
            State.RESCHEDULE_LOOKUP,
            State.ESCALATED,
            State.ENDED,
            State.INFO_ANSWER,
        }
    ),
    State.COLLECT: frozenset(
        {
            State.COLLECT,
            State.OFFER_SLOTS,
            State.CONFIRM,
            State.ESCALATED,
            State.ENDED,
            State.INFO_ANSWER,
        }
    ),
    State.OFFER_SLOTS: frozenset(
        {
            State.OFFER_SLOTS,
            State.CONFIRM,
            State.COLLECT,
            State.ESCALATED,
            State.ENDED,
            State.INFO_ANSWER,
        }
    ),
    State.CONFIRM: frozenset(
        {
            State.BOOKED,
            State.COLLECT,
            State.OFFER_SLOTS,
            State.ESCALATED,
            State.ENDED,
            State.INFO_ANSWER,
        }
    ),
    State.BOOKED: frozenset(
        {
            State.ENDED,
            State.CANCEL_LOOKUP,
            State.RESCHEDULE_LOOKUP,
            State.INFO_ANSWER,
        }
    ),
    State.CANCEL_LOOKUP: frozenset(
        {
            State.CANCEL_LOOKUP,
            State.CANCEL_CONFIRM,
            State.ESCALATED,
            State.ENDED,
            State.INFO_ANSWER,
        }
    ),
    State.CANCEL_CONFIRM: frozenset(
        {State.CANCEL_CONFIRM, State.ENDED, State.ESCALATED, State.INFO_ANSWER}
    ),
    State.RESCHEDULE_LOOKUP: frozenset(
        {State.RESCHEDULE_LOOKUP, State.COLLECT, State.ESCALATED, State.ENDED, State.INFO_ANSWER}
    ),
    # INFO_ANSWER is entered from any live state and returns to the state it came
    # from; see is_allowed_transition.
    State.INFO_ANSWER: frozenset(),
    State.ESCALATED: frozenset({State.ENDED}),
    State.ENDED: frozenset(),
}


def is_allowed_transition(
    source: State,
    target: State,
    info_return_state: Optional[State] = None,
) -> bool:
    """Whether ``source -> target`` is a legal edge of the machine.

    Two edges depend on context rather than on a fixed table:

    * any live state may enter ``INFO_ANSWER`` to answer a question,
    * ``INFO_ANSWER`` may return to the state it interrupted.
    """
    if source is State.ESCALATED:
        return target is State.ENDED
    if source is State.ENDED:
        return False
    if target is State.INFO_ANSWER:
        return True
    if source is State.INFO_ANSWER:
        return info_return_state is not None and target is info_return_state
    return target in ALLOWED_TRANSITIONS.get(source, frozenset())


def describe_machine() -> Dict[str, list[str]]:
    """Return the machine as plain data, for docs and for the README diagram."""
    described: Dict[str, list[str]] = {}
    for state in State:
        if state is State.INFO_ANSWER:
            targets = {
                other.value
                for other in State
                if other not in TERMINAL_STATES and other is not State.GREETING
            }
        else:
            targets = {target.value for target in ALLOWED_TRANSITIONS[state]}
        described[state.value] = sorted(targets)
    return described
