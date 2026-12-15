"""Arabic normalisation keeps matching robust and the original letters intact."""

from __future__ import annotations

from voiceagent.nlu.normalize import clean_text, normalize_arabic, normalize_text


def test_hamza_and_ta_marbuta_are_folded() -> None:
    assert normalize_arabic("أحجز") == "احجز"
    assert normalize_arabic("استشارة") == "استشاره"
    assert normalize_arabic("مصطفى") == "مصطفي"


def test_diacritics_and_tatweel_are_removed() -> None:
    assert clean_text("أَحْجِزْ") == "أحجز"
    assert normalize_arabic("أحجـز") == "احجز"


def test_arabic_indic_digits_become_ascii() -> None:
    assert normalize_arabic("الساعة ٣") == "الساعه 3"
    assert normalize_arabic("٠١٠١٢٣٤٥٦٧٨") == "01012345678"


def test_punctuation_is_dropped_but_slashes_survive() -> None:
    assert normalize_arabic("تحب أحجز؟!") == "تحب احجز"
    assert normalize_arabic("15/12") == "15/12"


def test_spans_read_back_the_original_letters() -> None:
    text = normalize_text("اسمي أحمد محمود")
    start = text.normalized.index("احمد")
    assert text.span_text(start, start + 4) == "أحمد"


def test_normalised_and_original_have_the_same_length() -> None:
    text = normalize_text("أهلاً، عايز أحجز ميعاد بكرة")
    assert len(text.normalized) == len(text.original)
