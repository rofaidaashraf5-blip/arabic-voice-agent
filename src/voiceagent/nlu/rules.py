"""Rule based understanding tuned for Egyptian Arabic clinic calls.

This is the default provider and it needs no network and no API key. Every rule
is a named regular expression over normalised text, so a wrong answer can be
traced to the exact rule that fired: the ``matched_rules`` field of an
:class:`~voiceagent.models.NLUResult` lists them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

from ..config import ClinicConfig
from ..models import Entities, Intent, NLUResult
from .base import NLUContext
from .normalize import NormalizedText, normalize_text


@dataclass(frozen=True)
class IntentRule:
    """One named pattern that votes for an intent.

    ``weight`` is how strongly the pattern votes. Distinctive phrases such as
    ``بكام`` weigh 2, ambiguous single words such as ``حجز`` weigh 1, so a short
    or vague answer ends up below the confidence threshold and gets clarified
    instead of guessed at.
    """

    intent: Intent
    label: str
    pattern: str
    weight: float

    def compiled(self) -> re.Pattern[str]:
        """Return the compiled regular expression for this rule."""
        return re.compile(self.pattern)


RULES: Tuple[IntentRule, ...] = (
    # Book an appointment.
    IntentRule(Intent.BOOK, "book.verb", r"\bاحجز\b", 2.0),
    IntentRule(Intent.BOOK, "book.want_slot", r"عا(يز|وزه|وز)\s+(احجز|ميعاد|حجز|موعد)", 2.5),
    IntentRule(Intent.BOOK, "book.noun", r"\bحجز\b", 1.0),
    IntentRule(Intent.BOOK, "book.appointment", r"\bميعاد\b|\bموعد\b", 1.0),
    IntentRule(Intent.BOOK, "book.english", r"\bbook\b|\bappointment\b", 2.0),
    IntentRule(
        Intent.BOOK,
        "book.want_service",
        r"(عايز|عاوزه|عاوز|محتاج|محتاجه|حابب|حابه)\s+(كشف|تنظيف|حشو|تقويم|خلع|اشعه)",
        2.0,
    ),
    # Move an existing appointment.
    IntentRule(Intent.RESCHEDULE, "reschedule.move", r"(اغير|اعدل|غير)\s*(لي)?\s*(الميعاد|الموعد|الحجز)", 3.0),
    IntentRule(Intent.RESCHEDULE, "reschedule.delay", r"\b(ااجل|اجل|تاجيل|اتاجل)\b", 2.5),
    IntentRule(Intent.RESCHEDULE, "reschedule.again", r"(ميعاد|موعد|حجز)\s+(تاني|جديد)", 2.0),
    IntentRule(Intent.RESCHEDULE, "reschedule.english", r"\breschedul", 2.5),
    # Cancel.
    IntentRule(Intent.CANCEL, "cancel.noun", r"\bالغاء\b", 2.5),
    IntentRule(Intent.CANCEL, "cancel.verb", r"\bالغي\b|\bيلغي\b|\bتلغي\b", 2.5),
    IntentRule(Intent.CANCEL, "cancel.phrase", r"مش\s+(عايز|عاوزه|عايزه|محتاج)\s+(الحجز|الميعاد)", 3.0),
    IntentRule(Intent.CANCEL, "cancel.english", r"\bcancel\b", 2.5),
    # Questions the agent answers without booking anything.
    IntentRule(Intent.ASK_HOURS, "hours.work", r"مواعيد\s*(العمل|الشغل)|ساعات\s*العمل", 2.5),
    IntentRule(Intent.ASK_HOURS, "hours.open", r"بتفتح|تفتحوا|فاتحين|بتقفل|تقفلوا|امتي\s*(تفتح|بتفتح)", 2.0),
    IntentRule(Intent.ASK_HOURS, "hours.english", r"\bopening hours\b|\bwhat time.*open\b", 2.0),
    IntentRule(Intent.ASK_PRICE, "price.how_much", r"\bبكام\b|\bبكم\b", 2.5),
    IntentRule(Intent.ASK_PRICE, "price.noun", r"\bالسعر\b|\bسعر\b|\bالتكلفه\b|\bتكلفه\b", 2.0),
    IntentRule(Intent.ASK_PRICE, "price.english", r"\bprice\b|\bcost\b|\bhow much\b", 2.0),
    # Hand off to a person.
    IntentRule(Intent.HUMAN, "human.talk", r"(اتكلم|اكلم|احكي)\s*(مع|معايا)?\s*(حد|موظف|مسؤول|شخص|بني ادم)", 3.0),
    IntentRule(Intent.HUMAN, "human.employee", r"موظف|مسؤول|مندوب", 2.0),
    IntentRule(Intent.HUMAN, "human.person", r"\bبني ادم\b|\bحد بشري\b", 2.5),
    IntentRule(Intent.HUMAN, "human.english", r"\bhuman\b|\breal person\b|\bspeak to (a|an) (person|agent)\b", 2.5),
    # Short answers.
    IntentRule(Intent.AFFIRM, "affirm.yes", r"^(ايوه|ايوا|ايوة|ايوه كده|تمام|ماشي|اكيد|بالتاكيد|طبعا|اوك|اوكيه|اوكي|يلا|yes|ok|okay|sure)\b", 2.0),
    IntentRule(Intent.AFFIRM, "affirm.verb", r"\b(ايوه|تمام)\b", 1.5),
    IntentRule(Intent.AFFIRM, "affirm.msa", r"^(نعم|اجل تمام|بلى)\b", 2.0),
    IntentRule(Intent.DENY, "deny.no", r"^(لا|لأ|مش|no|nope)\b", 2.0),
    IntentRule(Intent.DENY, "deny.refuse", r"(مش\s+عايز|مش\s+عاوزه|خلاص\s+لا|بلاش)", 2.0),
    # Social turns.
    IntentRule(Intent.GREETING, "greeting.hello", r"السلام\s*عليكم|اهلا|مرحبا|هاي|هالو|hello|^hi\b", 2.0),
    IntentRule(Intent.GREETING, "greeting.daytime", r"صباح\s*الخير|مساء\s*الخير", 2.0),
    IntentRule(Intent.GOODBYE, "goodbye.thanks", r"^(شكرا|متشكر|متشكره|تسلم|تسلمي)\b", 2.0),
    IntentRule(Intent.GOODBYE, "goodbye.bye", r"^(سلام|باي|مع\s*السلامه|bye|goodbye)\b", 2.0),
)

_WEEKDAYS: Dict[str, int] = {
    "السبت": 5,
    "الاحد": 6,
    "الاتنين": 0,
    "الاثنين": 0,
    "الثلاث": 1,
    "الثلاثاء": 1,
    "الاربع": 2,
    "الاربعاء": 2,
    "الخميس": 3,
    "الجمعه": 4,
}

_MONTHS: Dict[str, int] = {
    "يناير": 1,
    "فبراير": 2,
    "مارس": 3,
    "ابريل": 4,
    "مايو": 5,
    "يونيو": 6,
    "يوليو": 7,
    "اغسطس": 8,
    "سبتمبر": 9,
    "اكتوبر": 10,
    "نوفمبر": 11,
    "ديسمبر": 12,
}

# Words that are never a patient's name, used to keep "انا عايز احجز" from
# booking a patient called "عايز".
_NOT_A_NAME = frozenset(
    {
        "عايز",
        "عايزه",
        "عاوز",
        "عاوزه",
        "محتاج",
        "محتاجه",
        "ممكن",
        "بسال",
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
        "حابب",
        "حابه",
        "ميعاد",
        "موعد",
        "حجز",
        "احجز",
        "كشف",
        "النهارده",
        "بكره",
        "بكره",
        "سلام",
        "شكرا",
        "السلام",
        "عليكم",
        "بكام",
        "مواعيد",
        "بتفتح",
    }
)

_NAME_TOKEN = r"[\u0621-\u064a]{2,}"

_NAME_PATTERNS: Tuple[str, ...] = (
    r"(?:اسمي|الاسم)\s+(?P<name>" + _NAME_TOKEN + r"(?:\s+" + _NAME_TOKEN + r")?)",
    r"(?:معاك|معك|معايا)\s+(?P<name>" + _NAME_TOKEN + r"(?:\s+" + _NAME_TOKEN + r")?)",
    r"\bانا\s+(?P<name>" + _NAME_TOKEN + r"(?:\s+" + _NAME_TOKEN + r")?)",
)


def _search_group(pattern: str, text: NormalizedText) -> Optional[Tuple[str, int, int]]:
    """Return the first capture group, its text and its span, or ``None``."""
    match = re.search(pattern, text.normalized)
    if match is None or "name" not in match.groupdict():
        return None
    start, end = match.span("name")
    return match.group("name").strip(), start, end


def _looks_like_name(value: str) -> bool:
    """Whether a candidate string could be a person's name."""
    words = value.split()
    if not words or len(words) > 3:
        return False
    return all(word not in _NOT_A_NAME for word in words)


def extract_name(text: NormalizedText) -> Optional[str]:
    """Extract a patient name from phrases like ``اسمي أحمد محمود``."""
    for pattern in _NAME_PATTERNS:
        found = _search_group(pattern, text)
        if found is None:
            continue
        value, start, end = found
        if not _looks_like_name(value):
            continue
        return text.span_text(start, end)
    return None


def extract_service(text: NormalizedText, config: ClinicConfig) -> Optional[str]:
    """Map a service keyword in the utterance to a configured service id."""
    for service in config.services:
        for keyword in service.keywords:
            if keyword in text.normalized:
                return service.service_id
    return None


def extract_day(text: NormalizedText, today: date) -> Optional[str]:
    """Resolve a day expression to an ISO date.

    Handles explicit dates (``15/12``, ``15 ديسمبر``), relative words
    (``النهاردة``, ``بكره``, ``بعد بكره``) and weekday names, including
    ``يوم الخميس الجاي`` for the following week.
    """
    normalized = text.normalized

    numeric = re.search(r"\b(\d{1,2})\s*/\s*(\d{1,2})(?:\s*/\s*(\d{2,4}))?\b", normalized)
    if numeric:
        day_number, month_number = int(numeric.group(1)), int(numeric.group(2))
        year = int(numeric.group(3)) if numeric.group(3) else today.year
        if year < 100:
            year += 2000
        resolved = _safe_date(year, month_number, day_number)
        if resolved is not None:
            if resolved < today:
                resolved = _safe_date(year + 1, month_number, day_number) or resolved
            return resolved.isoformat()

    named = re.search(
        r"\b(\d{1,2})\s+(" + "|".join(_MONTHS) + r")\b",
        normalized,
    )
    if named:
        resolved = _safe_date(today.year, _MONTHS[named.group(2)], int(named.group(1)))
        if resolved is not None:
            if resolved < today:
                resolved = _safe_date(today.year + 1, _MONTHS[named.group(2)], int(named.group(1)))
            if resolved is not None:
                return resolved.isoformat()

    if "بعد بكره" in normalized or "بعد بكرة" in normalized:
        return (today + timedelta(days=2)).isoformat()
    if "بكره" in normalized or "غدا" in normalized:
        return (today + timedelta(days=1)).isoformat()
    if "النهارده" in normalized or "النهاردة" in normalized or "اليوم" in normalized:
        return today.isoformat()

    for word, weekday in _WEEKDAYS.items():
        if re.search(r"\b" + word + r"\b", normalized):
            delta = (weekday - today.weekday()) % 7
            if delta == 0:
                delta = 7
            if re.search(r"(الجاي|الجاي|القادم|القادمه|الجايه)", normalized):
                delta += 7
            return (today + timedelta(days=delta)).isoformat()

    return None


def _safe_date(year: int, month: int, day: int) -> Optional[date]:
    """Build a date, returning ``None`` when the numbers are not a real date."""
    try:
        return date(year, month, day)
    except ValueError:
        return None


_PERIOD_WORDS: Tuple[Tuple[str, int], ...] = (
    ("بعد الضهر", 12),
    ("الضهر", 12),
    ("العصر", 12),
    ("المسا", 12),
    ("مساء", 12),
    ("مسائا", 12),
    ("بالليل", 12),
    ("الليل", 12),
    ("الصبح", 0),
    ("الفجر", 0),
)

_STANDALONE_TIMES: Tuple[Tuple[str, str], ...] = (
    ("بعد الضهر", "14:00"),
    ("العصر", "15:00"),
    ("بالليل", "19:00"),
)


def extract_time(text: NormalizedText) -> Optional[str]:
    """Resolve a time expression to ``HH:MM`` on a 24 hour clock."""
    normalized = text.normalized
    hour: Optional[int] = None
    minute = 0

    patterns: Sequence[Tuple[str, int]] = (
        (r"(?:الساعه|الساعة)\s*(\d{1,2})\s*:\s*(\d{2})", 2),
        (r"(?:الساعه|الساعة)\s*(\d{1,2})", 1),
        (r"\b(\d{1,2})\s*:\s*(\d{2})\b", 2),
        (r"\b(\d{1,2})\s*(?:ونص|والنص)\b", 1),
        (r"\b(\d{1,2})\s*و\s*الربع\b", 1),
        (r"\b(\d{1,2})\s*الا\s*ربع\b", 1),
        (r"\b(\d{1,2})\s*و\s*(\d{2})\b", 2),
    )

    word_hour = re.search(
        r"(?:الساعه|الساعة)\s+(?:ال)?(" + "|".join(ARABIC_DIGIT_WORDS) + r")\b", normalized
    )
    if word_hour is not None:
        spoken = word_hour.group(1)
        hour = int(ARABIC_DIGIT_WORDS[spoken])
        if re.search(r"(والنصف|و النصف|ونص|والنص)", normalized):
            minute = 30
        elif re.search(r"(والربع|و الربع)", normalized):
            minute = 15
        return _apply_period(normalized, hour, minute)

    for pattern, groups in patterns:
        match = re.search(pattern, normalized)
        if match is None:
            continue
        hour = int(match.group(1))
        if "ونص" in match.group(0):
            minute = 30
        elif "و الربع" in match.group(0) or "والربع" in match.group(0):
            minute = 15
        elif "الا ربع" in match.group(0):
            hour = (hour - 1) % 24
            minute = 45
        elif groups == 2:
            minute = int(match.group(2))
        break

    if hour is None:
        for phrase, value in _STANDALONE_TIMES:
            if phrase in normalized:
                return value
        return None

    return _apply_period(normalized, hour, minute)


def _apply_period(normalized: str, hour: int, minute: int) -> Optional[str]:
    """Shift an hour by the part of day the caller named, then format it."""
    for word, offset in _PERIOD_WORDS:
        if word in normalized:
            if offset == 12 and hour < 12:
                hour += 12
            elif offset == 0 and hour == 12:
                hour = 0
            break

    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        return None
    return f"{hour:02d}:{minute:02d}"


def normalize_msisdn(digits: str) -> Optional[str]:
    """Turn any common Egyptian mobile spelling into ``01XXXXXXXXX``."""
    value = re.sub(r"\D", "", digits)
    if value.startswith("0020"):
        value = value[4:]
    elif value.startswith("20") and len(value) == 12:
        value = value[2:]
    if value.startswith("1") and len(value) == 10:
        value = "0" + value
    if re.fullmatch(r"01[0125]\d{8}", value):
        return value
    return None



# Callers say numbers, they do not type them: on a phone line a mobile number
# arrives as "صفر واحد صفر واحد ..." and a time as "الساعة العاشرة". Speech
# recognition also returns those words, so the understanding layer converts them
# back to digits. Keys are in normalised form.
ARABIC_DIGIT_WORDS: Dict[str, str] = {
    "صفر": "0",
    "زيرو": "0",
    "واحد": "1",
    "واحده": "1",
    "اثنان": "2",
    "اثنين": "2",
    "اتنين": "2",
    "ثنان": "2",
    "تنين": "2",
    "ثلاثه": "3",
    "تلاته": "3",
    "ثلاث": "3",
    "تلات": "3",
    "اربعه": "4",
    "اربع": "4",
    "خمسه": "5",
    "خمس": "5",
    "سته": "6",
    "ست": "6",
    "سبعه": "7",
    "سبع": "7",
    "ثمانيه": "8",
    "تمانيه": "8",
    "ثمان": "8",
    "تمان": "8",
    "اتمانيه": "8",
    "اتمانية": "8",
    "تسعه": "9",
    "تسع": "9",
    "تاسعه": "9",
    "عشره": "10",
    "عشر": "10",
    "عاشر": "10",
    "عاشره": "10",
}


def digits_from_words(normalized: str) -> Optional[str]:
    """Convert spoken digit words into a digit string.

    A phone number arrives as eight or more digit words in a row. Recognition
    sometimes drops a stray word between them ("... ثلاثة في اربعة ..."), so the
    digit words of the utterance are read in order and only the count matters.
    Eight is the threshold: a phone number has eleven, a house number or a price
    does not come close.
    """
    digits: List[str] = []
    for word in normalized.split():
        key = word
        # Callers join spoken digits with "و" ("صفر واحد وصفر واحد") and
        # recognition sometimes keeps the article, so both are folded away.
        for prefix in ("و", "ال"):
            if key.startswith(prefix) and key[len(prefix):] in ARABIC_DIGIT_WORDS:
                key = key[len(prefix):]
        if key in ARABIC_DIGIT_WORDS:
            digits.append(ARABIC_DIGIT_WORDS[key])
    if len(digits) >= 8:
        return "".join(digits)
    return None


def extract_phone(text: NormalizedText) -> Optional[str]:
    """Extract an Egyptian mobile number, allowing spaces inside the digits."""
    normalized = text.normalized
    for match in re.finditer(r"\d[\d\s]{7,}\d", normalized):
        candidate = normalize_msisdn(match.group(0))
        if candidate is not None:
            return candidate
    for match in re.finditer(r"\d{9,12}", normalized):
        candidate = normalize_msisdn(match.group(0))
        if candidate is not None:
            return candidate
    spoken = digits_from_words(normalized)
    if spoken is not None:
        return normalize_msisdn(spoken)
    return None


class RuleBasedNLU:
    """Offline understanding provider: named regex rules plus entity extractors."""

    name = "rules"
    requires_network = False

    def __init__(self, rules: Sequence[IntentRule] = RULES) -> None:
        self._rules: Tuple[IntentRule, ...] = tuple(rules)
        self._compiled: Tuple[Tuple[IntentRule, re.Pattern[str]], ...] = tuple(
            (rule, rule.compiled()) for rule in self._rules
        )

    def describe_rules(self) -> List[Dict[str, object]]:
        """Return the rule table, for docs and for debugging a wrong answer."""
        return [
            {
                "intent": rule.intent.value,
                "label": rule.label,
                "pattern": rule.pattern,
                "weight": rule.weight,
            }
            for rule in self._rules
        ]

    def parse(self, text: str, context: NLUContext) -> NLUResult:
        """Score every rule, take the winner, then extract entities."""
        normalized = normalize_text(text)
        scores: Dict[Intent, float] = {}
        matched: Dict[Intent, List[str]] = {}

        for rule, pattern in self._compiled:
            if pattern.search(normalized.normalized):
                scores[rule.intent] = scores.get(rule.intent, 0.0) + rule.weight
                matched.setdefault(rule.intent, []).append(rule.label)

        entities = self._extract_entities(normalized, context)

        if not scores:
            intent = Intent.PROVIDE_INFO if not entities.is_empty() else Intent.UNKNOWN
            confidence = 0.75 if intent is Intent.PROVIDE_INFO else 0.0
            return NLUResult(
                intent=intent,
                confidence=confidence,
                entities=entities,
                matched_rules=[],
                provider=self.name,
                raw_text=text,
            )

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        intent, best_score = ranked[0]
        confidence = min(0.95, 0.55 + 0.1 * (best_score - 1.0))

        if len(ranked) > 1:
            runner_up_intent, runner_up_score = ranked[1]
            if runner_up_score >= best_score - 0.5:
                confidence -= 0.15

        return NLUResult(
            intent=intent,
            confidence=round(max(confidence, 0.05), 3),
            entities=entities,
            matched_rules=list(matched.get(intent, [])),
            provider=self.name,
            raw_text=text,
        )

    def _extract_entities(self, text: NormalizedText, context: NLUContext) -> Entities:
        """Run every entity extractor over the normalised utterance."""
        return Entities(
            name=extract_name(text),
            service=extract_service(text, context.config),
            day=extract_day(text, context.today),
            time=extract_time(text),
            phone=extract_phone(text),
        )
