"""The state machine's edges are explicit and enforced."""

from __future__ import annotations

import pytest

from voiceagent.dialogue.states import (
    ALLOWED_TRANSITIONS,
    State,
    describe_machine,
    is_allowed_transition,
)


@pytest.mark.parametrize(
    ("source", "target"),
    [
        (State.GREETING, State.INTENT_DISCOVERY),
        (State.INTENT_DISCOVERY, State.COLLECT),
        (State.COLLECT, State.OFFER_SLOTS),
        (State.COLLECT, State.CONFIRM),
        (State.OFFER_SLOTS, State.CONFIRM),
        (State.CONFIRM, State.BOOKED),
        (State.BOOKED, State.CANCEL_LOOKUP),
        (State.RESCHEDULE_LOOKUP, State.COLLECT),
        (State.CANCEL_CONFIRM, State.ENDED),
    ],
)
def test_legal_edges(source: State, target: State) -> None:
    assert is_allowed_transition(source, target)


@pytest.mark.parametrize(
    ("source", "target"),
    [
        (State.GREETING, State.BOOKED),
        (State.INTENT_DISCOVERY, State.CONFIRM),
        (State.BOOKED, State.COLLECT),
        (State.ENDED, State.COLLECT),
        (State.ESCALATED, State.COLLECT),
    ],
)
def test_illegal_edges(source: State, target: State) -> None:
    assert not is_allowed_transition(source, target)


def test_info_answer_can_be_entered_and_left() -> None:
    assert is_allowed_transition(State.COLLECT, State.INFO_ANSWER)
    assert is_allowed_transition(State.INFO_ANSWER, State.COLLECT, info_return_state=State.COLLECT)
    assert not is_allowed_transition(
        State.INFO_ANSWER, State.BOOKED, info_return_state=State.COLLECT
    )


def test_every_state_is_described() -> None:
    described = describe_machine()
    assert set(described) == {state.value for state in State}
    assert set(described) == set(ALLOWED_TRANSITIONS)
    assert described[State.ENDED.value] == []
