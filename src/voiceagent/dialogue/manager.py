"""The dialogue manager: an explicit finite state machine for one call.

Each caller turn goes through the same four steps:

1. the understanding provider turns words into an intent plus entities,
2. the current state decides what that means,
3. slots are validated before they are stored,
4. every state change is appended to the call's transition log.

Nothing about the dialogue is hidden in a prompt: the state, the pending slot,
the clarification count and the offered slots are all fields of this object and
all of them end up in the call's JSON record.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Callable, Dict, List, Optional, Tuple
from uuid import uuid4

from ..booking.store import AppointmentStore, InvalidBookingState, SlotUnavailable
from ..config import ClinicConfig
from ..logging_config import get_logger
from ..models import (
    AgentTurn,
    BookingRecord,
    CallSession,
    Entities,
    Intent,
    NLUResult,
    SlotName,
    SlotValue,
    Transition,
    TurnRecord,
)
from ..nlu.base import NLUContext, NLUProvider
from ..nlu.normalize import normalize_text
from ..nlu.rules import extract_day, extract_phone, extract_time
from . import slots as slot_rules
from .formatting import (
    format_day_ar,
    format_day_en,
    format_phone,
    format_slot_list_ar,
    format_slot_list_en,
    format_time_ar,
    format_time_en,
)
from .slots import SlotValidation
from .states import State, TERMINAL_STATES, is_allowed_transition

LOGGER = get_logger("dialogue.manager")

SLOT_ORDER: Tuple[SlotName, ...] = (
    SlotName.NAME,
    SlotName.SERVICE,
    SlotName.DAY,
    SlotName.TIME,
    SlotName.PHONE,
)

GREETING_AR = (
    "أهلاً بيك في عيادة النور، معك المساعد الصوتي للعيادة. "
    "تحب تحجز ميعاد، تلغي حجز، ولا تسأل عن حاجة؟"
)
GREETING_EN = (
    "Welcome to Al-Nour Clinic, this is the clinic's voice assistant. "
    "Would you like to book an appointment, cancel one, or ask a question?"
)

CLARIFY_INTENT_AR = (
    "معلش، مش فاهم قصدك. تحب تحجز ميعاد، تلغي حجز، ولا تسأل عن حاجة؟"
)
CLARIFY_INTENT_EN = (
    "Sorry, I did not understand that. Would you like to book, cancel, or ask a question?"
)

CLARIFY_AGAIN_AR = "معلش، ممكن توضحلي تاني؟"
CLARIFY_AGAIN_EN = "Sorry, could you say that again?"

ESCALATE_AR = (
    "تمام، هحولك لواحد من فريق العيادة دلوقتي. استنى لحظة على الخط من فضلك."
)
ESCALATE_EN = (
    "Of course, I am transferring you to a member of the clinic team now. "
    "Please hold the line."
)

FAREWELL_AR = "شكراً لاتصالك بعيادة النور، يوم سعيد."
FAREWELL_EN = "Thank you for calling Al-Nour Clinic. Have a good day."


class DialogueError(RuntimeError):
    """Raised when the dialogue is asked to make an illegal state change."""


class DialogueManager:
    """Drive one call, one caller turn at a time."""

    def __init__(
        self,
        config: ClinicConfig,
        store: AppointmentStore,
        nlu: NLUProvider,
        *,
        today: Optional[date] = None,
        clock: Optional[Callable[[], datetime]] = None,
        session_id: Optional[str] = None,
    ) -> None:
        self.config = config
        self.store = store
        self.nlu = nlu
        self.today = today or date.today()
        self._clock: Callable[[], datetime] = clock or datetime.now

        self._state = State.GREETING
        self._turn = 0
        self._info_return_state: Optional[State] = None
        self.pending_slot: Optional[SlotName] = None
        self._pending_error: Optional[SlotValidation] = None
        self._offered: List[str] = []
        self._selected_time: Optional[str] = None
        self._cancel_target: Optional[BookingRecord] = None
        self._reschedule_target: Optional[BookingRecord] = None
        self.clarification_count = 0

        self.session = CallSession(
            session_id=session_id or f"call-{uuid4().hex[:8]}",
            started_at=self._clock().isoformat(timespec="seconds"),
        )
        self.session.final_state = self._state.value

        self._handlers: Dict[State, Callable[[NLUResult], AgentTurn]] = {
            State.INTENT_DISCOVERY: self._handle_intent_discovery,
            State.COLLECT: self._handle_collect,
            State.OFFER_SLOTS: self._handle_offer,
            State.CONFIRM: self._handle_confirm,
            State.BOOKED: self._handle_booked,
            State.CANCEL_LOOKUP: self._handle_cancel_lookup,
            State.CANCEL_CONFIRM: self._handle_cancel_confirm,
            State.RESCHEDULE_LOOKUP: self._handle_reschedule_lookup,
        }

    # -- public API --------------------------------------------------------

    @property
    def state(self) -> State:
        """The current state of the machine."""
        return self._state

    def start(self) -> AgentTurn:
        """Play the greeting and move to intent discovery."""
        self._transition(State.INTENT_DISCOVERY, "call_started", "greeting played")
        return self._say(GREETING_AR, GREETING_EN)

    def handle(self, caller_text: str) -> AgentTurn:
        """Process one caller utterance and return the agent's reply."""
        if self._state in TERMINAL_STATES:
            raise DialogueError(
                f"call {self.session.session_id} already finished in {self._state.value}"
            )

        self._turn += 1
        context = NLUContext(
            today=self.today,
            config=self.config,
            pending_slot=None if self.pending_slot is None else self.pending_slot.value,
            current_state=self._state.value,
        )
        result = self.nlu.parse(caller_text, context)
        self._record_caller(caller_text, result)
        LOGGER.info(
            "turn %d state=%s intent=%s confidence=%.2f entities=%s",
            self._turn,
            self._state.value,
            result.intent.value,
            result.confidence,
            result.entities.as_dict(),
        )

        reply = self._dispatch(result)
        LOGGER.info("turn %d agent=%s state=%s", self._turn, reply.text_en[:60], reply.state)
        return reply

    def run_script(self, utterances: List[str]) -> List[AgentTurn]:
        """Play a whole scripted call, returning every agent turn.

        The script stops early when the call reaches a terminal state, which is
        what happens when a caller asks for a human in the middle of a script.
        """
        replies = [self.start()]
        for utterance in utterances:
            if self._state in TERMINAL_STATES:
                LOGGER.info(
                    "call finished in %s, ignoring the rest of the script", self._state.value
                )
                break
            replies.append(self.handle(utterance))
        return replies

    def close(self) -> None:
        """Stamp the session as finished if the caller never said goodbye."""
        if self.session.ended_at is None:
            self.session.ended_at = self._clock().isoformat(timespec="seconds")
        self.session.final_state = self._state.value

    # -- dispatch ----------------------------------------------------------

    def _dispatch(self, result: NLUResult) -> AgentTurn:
        """Route one understood turn to the handler for the current state."""
        if result.intent is Intent.HUMAN:
            return self._escalate("caller_asked_for_human", "caller asked for a human")
        if result.intent is Intent.ASK_HOURS:
            return self._answer_hours()
        if result.intent is Intent.ASK_PRICE:
            return self._answer_price()
        if result.intent is Intent.GOODBYE and self._state not in (State.CONFIRM, State.COLLECT):
            return self._end("caller_said_goodbye", FAREWELL_AR, FAREWELL_EN)

        handler = self._handlers.get(self._state)
        if handler is None:
            raise DialogueError(f"no handler for state {self._state.value}")
        return handler(result)

    # -- state handlers ----------------------------------------------------

    def _handle_intent_discovery(self, result: NLUResult) -> AgentTurn:
        """Work out why the caller called."""
        if result.intent is Intent.BOOK:
            return self._begin_booking(result.entities)
        if result.intent is Intent.CANCEL:
            self._transition(State.CANCEL_LOOKUP, "caller_wants_cancellation")
            self.pending_slot = SlotName.PHONE
            return self._ask_pending()
        if result.intent is Intent.RESCHEDULE:
            self._transition(State.RESCHEDULE_LOOKUP, "caller_wants_reschedule")
            self.pending_slot = SlotName.PHONE
            return self._ask_pending()
        if result.intent is Intent.GREETING:
            self._transition(State.INTENT_DISCOVERY, "caller_greeted", "greeting repeated")
            return self._say(GREETING_AR, GREETING_EN)
        if not result.entities.is_empty():
            # The caller opened with details ("عايز كشف بكرة الساعة 10").
            return self._begin_booking(result.entities)
        return self._clarify(CLARIFY_INTENT_AR, CLARIFY_INTENT_EN)

    def _begin_booking(self, entities: Optional[Entities] = None) -> AgentTurn:
        """Enter slot collection, keeping any details the caller already gave."""
        self._transition(State.COLLECT, "caller_wants_booking")
        if entities is not None:
            self._apply_entities(entities)
        missing = self._next_missing_slot()
        if missing is None:
            return self._offer_slots()
        self.pending_slot = missing
        return self._ask_pending()

    def _handle_collect(self, result: NLUResult) -> AgentTurn:
        """Fill slots from this turn, asking again when a value is unusable."""
        self._apply_entities(result.entities)

        if self.pending_slot is not None and self.pending_slot not in self.session.slots:
            outcome = self._interpret_pending(result.raw_text)
            if outcome is not None:
                if outcome.ok and outcome.value is not None:
                    self._store_slot(self.pending_slot, outcome.value, "caller_reply")
                    self._transition(
                        State.COLLECT,
                        f"collected:{self.pending_slot.value}",
                        "valid value accepted",
                    )
                    self.pending_slot = None
                    self._pending_error = None
                else:
                    self._pending_error = outcome
                    self.clarification_count += 1
                    self.session.clarification_count = self.clarification_count
                    LOGGER.info("clarification %d: %s", self.clarification_count, outcome.error_en)
                    if self.clarification_count > self.config.max_clarifications:
                        return self._escalate(
                            "repeated_invalid_slot",
                            f"could not collect {self.pending_slot.value}",
                        )
                    return self._ask_pending(outcome)

        missing = self._next_missing_slot()
        if missing is None:
            return self._offer_slots()
        self.pending_slot = missing
        return self._ask_pending()

    def _handle_offer(self, result: NLUResult) -> AgentTurn:
        """Handle the caller's answer to the offered slots."""
        if result.entities.day or result.entities.time:
            self._apply_entities(result.entities)
            return self._offer_slots()
        if result.intent is Intent.AFFIRM:
            if self._selected_time is None and self._offered:
                self._selected_time = self._offered[0]
            self._transition(State.CONFIRM, "caller_accepted_offer", self._selected_time or "")
            return self._say(*self._confirm_text())
        if result.intent is Intent.DENY:
            self._transition(State.COLLECT, "caller_rejected_offer")
            self.session.slots.pop(SlotName.DAY, None)
            self.session.slots.pop(SlotName.TIME, None)
            self.pending_slot = SlotName.DAY
            return self._ask_pending()
        return self._clarify(CLARIFY_AGAIN_AR, CLARIFY_AGAIN_EN)

    def _handle_confirm(self, result: NLUResult) -> AgentTurn:
        """Read the booking back, then commit it on a yes."""
        if result.entities.day or result.entities.time:
            self._apply_entities(result.entities)
            return self._offer_slots()
        if result.intent is Intent.AFFIRM:
            return self._commit()
        if result.intent is Intent.DENY:
            self._transition(State.COLLECT, "caller_rejected_confirmation")
            self.session.slots.pop(SlotName.DAY, None)
            self.session.slots.pop(SlotName.TIME, None)
            self.pending_slot = SlotName.DAY
            return self._ask_pending()
        return self._clarify(CLARIFY_AGAIN_AR, CLARIFY_AGAIN_EN)

    def _handle_booked(self, result: NLUResult) -> AgentTurn:
        """After a booking, only a follow-up action keeps the call alive."""
        if result.intent is Intent.CANCEL:
            self._transition(State.CANCEL_LOOKUP, "caller_wants_cancellation")
            self.pending_slot = SlotName.PHONE
            return self._ask_pending()
        if result.intent is Intent.RESCHEDULE:
            self._transition(State.RESCHEDULE_LOOKUP, "caller_wants_reschedule")
            self.pending_slot = SlotName.PHONE
            return self._ask_pending()
        return self._end("completed", FAREWELL_AR, FAREWELL_EN)

    def _handle_cancel_lookup(self, result: NLUResult) -> AgentTurn:
        """Find the caller's appointment by phone number before cancelling it."""
        outcome = self._phone_from_turn(result)
        if not outcome.ok or outcome.value is None:
            self._pending_error = outcome
            self.clarification_count += 1
            self.session.clarification_count = self.clarification_count
            if self.clarification_count > self.config.max_clarifications:
                return self._escalate("repeated_invalid_slot", "could not collect phone")
            return self._ask_pending(outcome)

        matches = self.store.find_active_by_phone(outcome.value)
        if not matches:
            self._pending_error = SlotValidation.rejected(
                "مفيش حجز مسجل بالرقم ده. ممكن تتأكد من الرقم؟",
                "I cannot find a booking on that number. Could you check it?",
            )
            self.clarification_count += 1
            self.session.clarification_count = self.clarification_count
            if self.clarification_count > self.config.max_clarifications:
                return self._escalate("booking_not_found", outcome.value)
            return self._ask_pending(self._pending_error)

        self._cancel_target = matches[0]
        self._transition(
            State.CANCEL_CONFIRM,
            "booking_found",
            f"{self._cancel_target.booking_id} {self._cancel_target.slot_date} "
            f"{self._cancel_target.slot_time}",
        )
        self.pending_slot = None
        service = self.config.service(self._cancel_target.service)
        text_ar = (
            f"لقيت حجز {service.name_ar} يوم "
            f"{format_day_ar(self._cancel_target.slot_date)} الساعة "
            f"{format_time_ar(self._cancel_target.slot_time)}. ألغي الحجز؟"
        )
        text_en = (
            f"I found a {service.name_en} booking on "
            f"{format_day_en(self._cancel_target.slot_date)} at "
            f"{format_time_en(self._cancel_target.slot_time)}. Shall I cancel it?"
        )
        return self._say(text_ar, text_en)

    def _handle_cancel_confirm(self, result: NLUResult) -> AgentTurn:
        """Cancel the found appointment only on an explicit yes."""
        if self._cancel_target is None:
            return self._escalate("missing_cancel_target", "no booking in context")
        if result.intent is Intent.AFFIRM:
            cancelled = self.store.cancel(self._cancel_target.booking_id)
            self.session.booking = cancelled
            self._transition(State.ENDED, "booking_cancelled", cancelled.booking_id)
            self.session.outcome = "cancelled"
            self.session.ended_at = self._clock().isoformat(timespec="seconds")
            return self._say(
                "تم إلغاء الحجز، والموعد رجع متاح تاني. شكراً لاتصالك بعيادة النور.",
                "The booking is cancelled and the slot is free again. "
                "Thank you for calling Al-Nour Clinic.",
            )
        if result.intent is Intent.DENY:
            self._transition(State.ENDED, "cancellation_declined")
            self.session.outcome = "cancellation_declined"
            self.session.ended_at = self._clock().isoformat(timespec="seconds")
            return self._say(
                "تمام، سبت الحجز زي ما هو. شكراً لاتصالك بعيادة النور.",
                "Fine, I left the booking as it is. Thank you for calling Al-Nour Clinic.",
            )
        return self._clarify(
            "محتاج أعرف: ألغي الحجز ولا أسيبه؟",
            "I need to know: cancel the booking, or keep it?",
        )

    def _handle_reschedule_lookup(self, result: NLUResult) -> AgentTurn:
        """Find the appointment, then collect a new day and time for it."""
        outcome = self._phone_from_turn(result)
        if not outcome.ok or outcome.value is None:
            self._pending_error = outcome
            self.clarification_count += 1
            self.session.clarification_count = self.clarification_count
            if self.clarification_count > self.config.max_clarifications:
                return self._escalate("repeated_invalid_slot", "could not collect phone")
            return self._ask_pending(outcome)

        matches = self.store.find_active_by_phone(outcome.value)
        if not matches:
            self._pending_error = SlotValidation.rejected(
                "مفيش حجز مسجل بالرقم ده. ممكن تتأكد من الرقم؟",
                "I cannot find a booking on that number. Could you check it?",
            )
            self.clarification_count += 1
            self.session.clarification_count = self.clarification_count
            if self.clarification_count > self.config.max_clarifications:
                return self._escalate("booking_not_found", outcome.value)
            return self._ask_pending(self._pending_error)

        self._reschedule_target = matches[0]
        self._store_slot(SlotName.NAME, self._reschedule_target.patient_name, "existing_booking")
        self._store_slot(SlotName.SERVICE, self._reschedule_target.service, "existing_booking")
        self._store_slot(SlotName.PHONE, self._reschedule_target.phone, "existing_booking")
        self.session.slots.pop(SlotName.DAY, None)
        self.session.slots.pop(SlotName.TIME, None)
        self._transition(
            State.COLLECT,
            "booking_found_for_reschedule",
            self._reschedule_target.booking_id,
        )
        self.pending_slot = SlotName.DAY
        service = self.config.service(self._reschedule_target.service)
        return self._say(
            f"لقيت حجز {service.name_ar} يوم "
            f"{format_day_ar(self._reschedule_target.slot_date)}. "
            "تحب تحوله ليوم إيه؟",
            f"I found your {service.name_en} booking on "
            f"{format_day_en(self._reschedule_target.slot_date)}. "
            "Which day would you like instead?",
        )

    # -- slot collection ---------------------------------------------------

    def _next_missing_slot(self) -> Optional[SlotName]:
        """Return the first slot the dialogue still needs, in collection order."""
        for slot in SLOT_ORDER:
            if slot not in self.session.slots:
                return slot
        return None

    def _store_slot(self, slot: SlotName, value: str, source: str) -> None:
        """Store a validated slot value on the session."""
        self.session.slots[slot] = SlotValue(name=slot, value=value, source=source)

    def _apply_entities(self, entities: Entities) -> None:
        """Validate and store every entity the caller volunteered this turn."""
        pairs = (
            (SlotName.NAME, entities.name),
            (SlotName.SERVICE, entities.service),
            (SlotName.DAY, entities.day),
            (SlotName.TIME, entities.time),
            (SlotName.PHONE, entities.phone),
        )
        for slot, raw in pairs:
            if raw is None:
                continue
            outcome = slot_rules.validate_slot(slot, raw, self.config, self.today)
            if outcome.ok and outcome.value is not None:
                self._store_slot(slot, outcome.value, "caller_utterance")
                if self._state is State.COLLECT:
                    self._transition(
                        State.COLLECT, f"collected:{slot.value}", "valid value accepted"
                    )
                if self.pending_slot is slot:
                    self.pending_slot = None
                    self._pending_error = None
            else:
                self._pending_error = outcome
                self.pending_slot = slot

    def _interpret_pending(self, raw_text: str) -> Optional[SlotValidation]:
        """Read a bare answer ("بكرة", "01012345678") as the pending slot."""
        slot = self.pending_slot
        if slot is None:
            return None
        normalized = normalize_text(raw_text)

        if slot is SlotName.NAME:
            return slot_rules.validate_name(normalized.original)
        if slot is SlotName.SERVICE:
            return slot_rules.validate_service(normalized.normalized, self.config)
        if slot is SlotName.DAY:
            day = extract_day(normalized, self.today)
            if day is None:
                return SlotValidation.rejected(
                    "معلش، اليوم إمتى بالتحديد؟ ممكن تقولي بكرة أو يوم الخميس مثلاً.",
                    "Sorry, which day exactly? You can say tomorrow or Thursday, for example.",
                )
            return slot_rules.validate_day(day, self.config, self.today)
        if slot is SlotName.TIME:
            time_value = extract_time(normalized)
            if time_value is None:
                return SlotValidation.rejected(
                    "معلش، الساعة كام بالتحديد؟",
                    "Sorry, what time exactly?",
                )
            return slot_rules.validate_time(time_value, self.config)
        if slot is SlotName.PHONE:
            phone = extract_phone(normalized)
            if phone is None:
                return slot_rules.validate_phone(normalized.normalized)
            return slot_rules.validate_phone(phone)
        return None

    def _phone_from_turn(self, result: NLUResult) -> SlotValidation:
        """Read a phone number from the entities or from the raw utterance."""
        if result.entities.phone:
            return slot_rules.validate_phone(result.entities.phone)
        normalized = normalize_text(result.raw_text)
        phone = extract_phone(normalized)
        if phone is None:
            return SlotValidation.rejected(
                "محتاج رقم الموبايل اللي اتحجز بيه.",
                "I need the mobile number the booking was made with.",
            )
        return slot_rules.validate_phone(phone)

    # -- availability and confirmation -------------------------------------

    def _offer_slots(self) -> AgentTurn:
        """Offer the requested time, alternatives, or a different day."""
        day_iso = self.session.slots[SlotName.DAY].value
        service_id = self.session.slots[SlotName.SERVICE].value
        service = self.config.service(service_id)
        day = date.fromisoformat(day_iso)
        requested = self.session.slots.get(SlotName.TIME)
        free = self.store.available_slots(day, service_id)

        if requested is not None and requested.value in free:
            self._selected_time = requested.value
            self._offered = [requested.value]
            self._transition(
                State.CONFIRM, "requested_slot_available", f"{day_iso} {requested.value}"
            )
            return self._say(*self._confirm_text())

        if free:
            self._offered = free[: self.config.max_offered_slots]
            self._selected_time = self._offered[0]
            requested_note_ar = ""
            requested_note_en = ""
            if requested is not None:
                self.session.slots.pop(SlotName.TIME, None)
                requested_note_ar = (
                    f"الساعة {format_time_ar(requested.value)} محجوزة. "
                )
                requested_note_en = f"{format_time_en(requested.value)} is taken. "
            self._transition(
                State.OFFER_SLOTS,
                "offering_alternatives",
                ",".join(self._offered),
            )
            text_ar = (
                f"{requested_note_ar}متاح يوم {format_day_ar(day_iso)} "
                f"{service.name_ar} الساعات دي: {format_slot_list_ar(self._offered)}. "
                "تحب أنسبهم؟"
            )
            text_en = (
                f"{requested_note_en}On {format_day_en(day_iso)} the free "
                f"{service.name_en} slots are {format_slot_list_en(self._offered)}. "
                "Shall I take the first one?"
            )
            return self._say(text_ar, text_en)

        # Nothing left on that day: name a few nearby days instead.
        alternatives = self._next_open_days(day, service_id)
        self.session.slots.pop(SlotName.DAY, None)
        self.session.slots.pop(SlotName.TIME, None)
        self.pending_slot = SlotName.DAY
        self._transition(State.COLLECT, "no_availability_on_day", day_iso)
        if not alternatives:
            return self._say(
                "معلش، مفيش مواعيد فاضية في الفترة الجاية. "
                "هحولك لفريق العيادة يساعدك.",
                "Sorry, there is no availability in the coming period. "
                "I will pass you to the clinic team.",
            )
        alternatives_ar = "، ".join(
            f"{format_day_ar(item_day)} ({format_slot_list_ar(times)})"
            for item_day, times in alternatives
        )
        alternatives_en = "; ".join(
            f"{format_day_en(item_day)} ({format_slot_list_en(times)})"
            for item_day, times in alternatives
        )
        return self._say(
            f"يوم {format_day_ar(day_iso)} مليان. أقرب مواعيد فاضية: {alternatives_ar}. "
            "تحب يوم إيه؟",
            f"{format_day_en(day_iso)} is full. The nearest free slots are: "
            f"{alternatives_en}. Which day suits you?",
        )

    def _next_open_days(
        self, after: date, service_id: str, limit: int = 3
    ) -> List[Tuple[str, List[str]]]:
        """Return the next few open days that still have free slots."""
        found: List[Tuple[str, List[str]]] = []
        for offset in range(1, self.config.booking_horizon_days + 1):
            candidate = date.fromordinal(after.toordinal() + offset)
            if not self.config.is_open_on(candidate.weekday()):
                continue
            free = self.store.available_slots(candidate, service_id)
            if not free:
                continue
            found.append((candidate.isoformat(), free[:2]))
            if len(found) >= limit:
                break
        return found

    def _confirm_text(self) -> Tuple[str, str]:
        """Build the readback the caller confirms before anything is written."""
        day_iso = self.session.slots[SlotName.DAY].value
        service = self.config.service(self.session.slots[SlotName.SERVICE].value)
        name = self.session.slots[SlotName.NAME].value
        phone = self.session.slots[SlotName.PHONE].value
        time_value = self._selected_time or ""

        if self._reschedule_target is not None:
            return (
                f"هحول حجز {service.name_ar} من "
                f"{format_day_ar(self._reschedule_target.slot_date)} الساعة "
                f"{format_time_ar(self._reschedule_target.slot_time)} ليوم "
                f"{format_day_ar(day_iso)} الساعة {format_time_ar(time_value)}. أأكد؟",
                f"I will move the {service.name_en} booking from "
                f"{format_day_en(self._reschedule_target.slot_date)} at "
                f"{format_time_en(self._reschedule_target.slot_time)} to "
                f"{format_day_en(day_iso)} at {format_time_en(time_value)}. Confirm?",
            )

        return (
            f"هسجل لك {service.name_ar} يوم {format_day_ar(day_iso)} الساعة "
            f"{format_time_ar(time_value)} باسم {name} على رقم {format_phone(phone)}. أأكد؟",
            f"I will book a {service.name_en} on {format_day_en(day_iso)} at "
            f"{format_time_en(time_value)} for {name} on {phone}. Confirm?",
        )

    def _commit(self) -> AgentTurn:
        """Write the booking: hold the slot, then confirm it."""
        day_iso = self.session.slots[SlotName.DAY].value
        time_value = self._selected_time or self.session.slots[SlotName.TIME].value
        service = self.config.service(self.session.slots[SlotName.SERVICE].value)

        try:
            if self._reschedule_target is not None:
                booking = self.store.reschedule(
                    self._reschedule_target.booking_id, day_iso, time_value
                )
                outcome = "rescheduled"
            else:
                held = self.store.hold(
                    day_iso,
                    time_value,
                    self.session.slots[SlotName.SERVICE].value,
                    self.session.slots[SlotName.NAME].value,
                    self.session.slots[SlotName.PHONE].value,
                )
                booking = self.store.confirm(held.booking_id)
                outcome = "booked"
        except SlotUnavailable:
            LOGGER.warning("slot %s %s was taken during confirmation", day_iso, time_value)
            self._transition(State.OFFER_SLOTS, "slot_taken_during_confirm", time_value)
            return self._offer_slots()
        except InvalidBookingState as error:
            LOGGER.error("could not commit booking: %s", error)
            return self._escalate("booking_conflict", str(error))

        self.session.booking = booking
        self.session.outcome = outcome
        self._transition(State.BOOKED, outcome, booking.booking_id)
        reference = booking.booking_id.upper()
        if outcome == "rescheduled":
            return self._say(
                f"تم تغيير الميعاد. حجزك {service.name_ar} يوم "
                f"{format_day_ar(booking.slot_date)} الساعة "
                f"{format_time_ar(booking.slot_time)}، ورقم الحجز {reference}.",
                f"The appointment moved. Your {service.name_en} is on "
                f"{format_day_en(booking.slot_date)} at "
                f"{format_time_en(booking.slot_time)}, booking reference {reference}.",
                booking=booking,
            )
        return self._say(
            f"اتأكد الحجز. {service.name_ar} يوم {format_day_ar(booking.slot_date)} "
            f"الساعة {format_time_ar(booking.slot_time)}، ورقم الحجز {reference}. "
            "لو محتاج تغير الميعاد كلمنا تاني.",
            f"Your booking is confirmed. {service.name_en} on "
            f"{format_day_en(booking.slot_date)} at "
            f"{format_time_en(booking.slot_time)}, booking reference {reference}. "
            "Call again if you need to change it.",
            booking=booking,
        )

    # -- information answers ----------------------------------------------

    def _answer_hours(self) -> AgentTurn:
        """Answer an opening hours question and return to the interrupted state."""
        return_state = self._state
        self._transition(State.INFO_ANSWER, "answer_hours")
        self._info_return_state = return_state
        self._transition(return_state, "info_answered")
        self._info_return_state = None
        return self._say(
            f"مواعيد العمل {self.config.working_hours_ar()}.",
            f"Our opening hours are {self.config.working_hours_en()}.",
        )

    def _answer_price(self) -> AgentTurn:
        """Answer a price question and return to the interrupted state."""
        return_state = self._state
        self._transition(State.INFO_ANSWER, "answer_price")
        self._info_return_state = return_state
        self._transition(return_state, "info_answered")
        self._info_return_state = None

        known = self.session.slots.get(SlotName.SERVICE)
        if known is not None:
            service = self.config.service(known.value)
            return self._say(
                f"{service.name_ar} بـ {service.price_egp} جنيه.",
                f"A {service.name_en} costs {service.price_egp} EGP.",
            )
        return self._say(
            f"الأسعار: {self.config.price_list_ar()}.",
            f"Prices: {self.config.price_list_en()}.",
        )

    # -- endings -----------------------------------------------------------

    def _clarify(self, text_ar: str, text_en: str) -> AgentTurn:
        """Ask again, and escalate when the caller stays unclear."""
        self.clarification_count += 1
        self.session.clarification_count = self.clarification_count
        LOGGER.info("clarification %d", self.clarification_count)
        if self.clarification_count > self.config.max_clarifications:
            return self._escalate("too_many_clarifications", "caller stayed unclear")
        return self._say(text_ar, text_en)

    def _escalate(self, reason: str, detail: str) -> AgentTurn:
        """Hand the call to a human and record why."""
        self._transition(State.ESCALATED, f"escalated:{reason}", detail)
        self.session.escalated = True
        self.session.escalation_reason = reason
        self.session.outcome = "escalated"
        self.session.ended_at = self._clock().isoformat(timespec="seconds")
        self.pending_slot = None
        return self._say(ESCALATE_AR, ESCALATE_EN, escalated=True)

    def _end(self, outcome: str, text_ar: str, text_en: str) -> AgentTurn:
        """Close the call politely, keeping a booking outcome that already happened."""
        self._transition(State.ENDED, f"ended:{outcome}")
        if self.session.booking is not None and outcome in ("caller_said_goodbye", "completed"):
            outcome = self.session.outcome
        self.session.outcome = outcome
        self.session.ended_at = self._clock().isoformat(timespec="seconds")
        return self._say(text_ar, text_en)

    # -- plumbing ----------------------------------------------------------

    def _ask_pending(self, error: Optional[SlotValidation] = None) -> AgentTurn:
        """Ask for the pending slot, repeating the error when there is one."""
        slot = self.pending_slot
        if slot is None:
            return self._say(CLARIFY_INTENT_AR, CLARIFY_INTENT_EN)
        question_ar, question_en = slot_rules.SLOT_QUESTIONS[slot]
        detail = error if error is not None else self._pending_error
        if detail is not None and not detail.ok:
            question_ar = f"{detail.error_ar} {question_ar}"
            question_en = f"{detail.error_en} {question_en}"
        self._pending_error = None
        return self._say(question_ar, question_en)

    def _transition(self, target: State, trigger: str, detail: str = "") -> None:
        """Record and apply one state change, refusing illegal edges."""
        if not is_allowed_transition(self._state, target, self._info_return_state):
            raise DialogueError(
                f"illegal transition {self._state.value} -> {target.value} ({trigger})"
            )
        self.session.transitions.append(
            Transition(
                turn=self._turn,
                from_state=self._state.value,
                to_state=target.value,
                trigger=trigger,
                detail=detail,
            )
        )
        LOGGER.debug("state %s -> %s (%s) %s", self._state.value, target.value, trigger, detail)
        self._state = target
        self.session.final_state = target.value

    def _record_caller(self, text: str, result: NLUResult) -> None:
        """Append the caller's turn, with its understanding, to the transcript."""
        self.session.turns.append(
            TurnRecord(
                turn=self._turn,
                speaker="caller",
                text_ar=text,
                text_en="",
                state=self._state.value,
                intent=result.intent.value,
                confidence=result.confidence,
                entities=result.entities.as_dict(),
                matched_rules=list(result.matched_rules),
            )
        )

    def _record_agent(self, turn: AgentTurn) -> None:
        """Append the agent's turn to the transcript."""
        self.session.turns.append(
            TurnRecord(
                turn=self._turn,
                speaker="agent",
                text_ar=turn.text_ar,
                text_en=turn.text_en,
                state=turn.state,
            )
        )

    def _say(
        self,
        text_ar: str,
        text_en: str,
        *,
        booking: Optional[BookingRecord] = None,
        escalated: bool = False,
    ) -> AgentTurn:
        """Build the agent turn, record it, and keep the session in sync."""
        turn = AgentTurn(
            text_ar=text_ar,
            text_en=text_en,
            state=self._state.value,
            expects_slot=None if self.pending_slot is None else self.pending_slot.value,
            booking=booking,
            escalated=escalated,
        )
        self.session.final_state = self._state.value
        self._record_agent(turn)
        return turn
