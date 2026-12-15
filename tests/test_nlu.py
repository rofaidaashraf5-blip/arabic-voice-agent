"""Intent parsing and entity extraction on fixed Egyptian Arabic utterances."""

from __future__ import annotations

from datetime import date

import pytest

from voiceagent.config import default_config
from voiceagent.models import Intent
from voiceagent.nlu.base import NLUContext
from voiceagent.nlu.rules import RuleBasedNLU

TODAY = date(2026, 12, 15)  # Tuesday


@pytest.fixture()
def nlu() -> RuleBasedNLU:
    return RuleBasedNLU()


@pytest.fixture()
def context() -> NLUContext:
    return NLUContext(today=TODAY, config=default_config())


@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        ("عايز أحجز ميعاد", Intent.BOOK),
        ("ممكن أحجز كشف بكرة", Intent.BOOK),
        ("عايز كشف", Intent.BOOK),
        ("عايز ألغي الحجز", Intent.CANCEL),
        ("الغاء الحجز من فضلك", Intent.CANCEL),
        ("عايز أغير الميعاد", Intent.RESCHEDULE),
        ("ممكن أأجل الميعاد لبكرة", Intent.RESCHEDULE),
        ("مواعيد العمل إيه؟", Intent.ASK_HOURS),
        ("بتفتحوا امتى", Intent.ASK_HOURS),
        ("الكشف بكام", Intent.ASK_PRICE),
        ("عايز أتكلم مع حد", Intent.HUMAN),
        ("حولني لموظف", Intent.HUMAN),
        ("تمام", Intent.AFFIRM),
        ("لا مش عايز", Intent.DENY),
        ("السلام عليكم", Intent.GREETING),
        ("شكراً، سلام", Intent.GOODBYE),
    ],
)
def test_intent_is_recognised(
    nlu: RuleBasedNLU, context: NLUContext, utterance: str, expected: Intent
) -> None:
    result = nlu.parse(utterance, context)
    assert result.intent is expected
    assert result.confidence >= 0.6
    assert result.matched_rules


def test_name_is_kept_with_its_original_letters(
    nlu: RuleBasedNLU, context: NLUContext
) -> None:
    result = nlu.parse("اسمي أحمد محمود", context)
    assert result.entities.name == "أحمد محمود"


def test_name_is_not_taken_from_a_booking_phrase(
    nlu: RuleBasedNLU, context: NLUContext
) -> None:
    result = nlu.parse("أنا عايز أحجز ميعاد", context)
    assert result.entities.name is None


@pytest.mark.parametrize(
    ("utterance", "expected_day"),
    [
        ("بكرة", "2026-12-16"),
        ("النهاردة", "2026-12-15"),
        ("بعد بكرة", "2026-12-17"),
        ("يوم الخميس", "2026-12-17"),
        ("يوم الخميس الجاي", "2026-12-24"),
        ("18/12", "2026-12-18"),
    ],
)
def test_day_expressions_resolve_to_dates(
    nlu: RuleBasedNLU, context: NLUContext, utterance: str, expected_day: str
) -> None:
    assert nlu.parse(utterance, context).entities.day == expected_day


@pytest.mark.parametrize(
    ("utterance", "expected_time"),
    [
        ("الساعة 10 الصبح", "10:00"),
        ("الساعة 3 العصر", "15:00"),
        ("2 ونص بعد الضهر", "14:30"),
        ("الساعة 11:30", "11:30"),
        ("بعد الضهر", "14:00"),
    ],
)
def test_time_expressions_resolve_to_hh_mm(
    nlu: RuleBasedNLU, context: NLUContext, utterance: str, expected_time: str
) -> None:
    assert nlu.parse(utterance, context).entities.time == expected_time


@pytest.mark.parametrize(
    "utterance",
    [
        "رقمي 01012345678",
        "تليفوني 0101 234 5678",
        "الرقم +201012345678",
        "٠١٠١٢٣٤٥٦٧٨",
    ],
)
def test_phone_is_normalised(
    nlu: RuleBasedNLU, context: NLUContext, utterance: str
) -> None:
    assert nlu.parse(utterance, context).entities.phone == "01012345678"


def test_service_keyword_maps_to_a_service_id(
    nlu: RuleBasedNLU, context: NLUContext
) -> None:
    assert nlu.parse("عايز تقويم", context).entities.service == "orthodontics"


def test_vague_answer_stays_below_the_confidence_threshold(
    nlu: RuleBasedNLU, context: NLUContext
) -> None:
    result = nlu.parse("حجز", context)
    assert result.intent is Intent.BOOK
    assert result.confidence < 0.6


def test_unknown_text_is_unknown_and_low_confidence(
    nlu: RuleBasedNLU, context: NLUContext
) -> None:
    result = nlu.parse("مممم مش عارف", context)
    assert result.intent is Intent.UNKNOWN
    assert result.confidence == 0.0


def test_slot_answer_without_an_intent_is_provide_info(
    nlu: RuleBasedNLU, context: NLUContext
) -> None:
    result = nlu.parse("الساعة 10 الصبح", context)
    assert result.intent is Intent.PROVIDE_INFO
    assert result.entities.time == "10:00"


def test_every_rule_has_a_unique_label(nlu: RuleBasedNLU) -> None:
    labels = [rule["label"] for rule in nlu.describe_rules()]
    assert len(labels) == len(set(labels))


def test_the_llm_provider_is_off_without_a_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voiceagent.nlu.llm import LLMProvider, MissingAPIKeyError

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = LLMProvider.from_env()
    assert provider.requires_network is True
    assert provider.is_available() is False
    with pytest.raises(MissingAPIKeyError):
        provider.parse("عايز أحجز", NLUContext(today=TODAY, config=default_config()))


def test_build_nlu_selects_a_provider_explicitly() -> None:
    from voiceagent.nlu import build_nlu

    assert build_nlu("rules").name == "rules"
    assert build_nlu("llm").name == "llm"
    with pytest.raises(ValueError):
        build_nlu("telepathy")


@pytest.mark.parametrize(
    ("utterance", "expected_time"),
    [
        ("الساعة العاشرة صباحا", "10:00"),
        ("الساعة التاسعة والنصف", "09:30"),
        ("الساعة عشر الصبح", "10:00"),
        ("الساعة العاشرة مساء", "22:00"),
    ],
)
def test_spoken_hour_words_are_understood(
    nlu: RuleBasedNLU, context: NLUContext, utterance: str, expected_time: str
) -> None:
    assert nlu.parse(utterance, context).entities.time == expected_time


def test_a_phone_number_spelled_out_loud_is_understood(
    nlu: RuleBasedNLU, context: NLUContext
) -> None:
    utterance = "رقمي صفر واحد صفر واحد اثنان ثلاثة أربعة خمسة ستة سبعة ثمانية"
    assert nlu.parse(utterance, context).entities.phone == "01012345678"


def test_msa_yes_is_an_affirmation(nlu: RuleBasedNLU, context: NLUContext) -> None:
    assert nlu.parse("نعم", context).intent is Intent.AFFIRM


def test_spoken_digits_survive_a_stray_word_from_recognition(
    nlu: RuleBasedNLU, context: NLUContext
) -> None:
    heard = "رقمه وصفر واحد وصفر واحد اثنان ثلاثة في اربعة خمسة الستة سبعة ثمانية"
    assert nlu.parse(heard, context).entities.phone == "01012345678"


def test_a_short_run_of_digit_words_is_not_a_phone(
    nlu: RuleBasedNLU, context: NLUContext
) -> None:
    assert nlu.parse("خمسة ستة سبعة", context).entities.phone is None
