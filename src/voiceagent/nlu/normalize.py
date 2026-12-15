"""Arabic text normalisation used by the rule based understanding layer.

Two properties matter here:

1. Egyptian callers write and speak the same word in several ways
   (``أحجز`` / ``احجز`` / ``أحجـز``), so matching happens on a normalised form.
2. The normalised form keeps a one-to-one character mapping with the cleaned
   original, so a matched span can be read back with its original letters.
   That is why ``اسمي أحمد`` books a patient called ``أحمد`` and not ``احمد``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TASHKEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"

_ARABIC_INDIC = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
_EXTENDED_ARABIC_INDIC = {ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")}

# One character in, one character out: these never change the length of a string.
_LETTER_FOLD = {
    ord("أ"): "ا",
    ord("إ"): "ا",
    ord("آ"): "ا",
    ord("ٱ"): "ا",
    ord("ى"): "ي",
    ord("ئ"): "ي",
    ord("ؤ"): "و",
    ord("ة"): "ه",
}

_PUNCTUATION = re.compile(r"[^0-9a-z\u0621-\u064a\s:/]")
_SPACES = re.compile(r"[ \t\r\n]+")


@dataclass(frozen=True)
class NormalizedText:
    """A normalised string plus the cleaned original it was derived from."""

    normalized: str
    original: str

    def span_text(self, start: int, end: int) -> str:
        """Return the original characters behind a span of the normalised text."""
        return self.original[start:end].strip()


def clean_text(text: str) -> str:
    """Remove diacritics and tatweel without touching anything else."""
    return _TASHKEEL.sub("", text).replace(_TATWEEL, "")


def normalize_text(text: str) -> NormalizedText:
    """Return the normalised form of ``text`` with an offset-preserving original.

    Letters are folded one-to-one, digits are transliterated, punctuation
    becomes a space and runs of spaces collapse. Collapsing is the one step that
    changes offsets, so it is applied to both strings identically.
    """
    cleaned = clean_text(text)
    folded = cleaned.translate(_LETTER_FOLD).translate(_ARABIC_INDIC)
    folded = folded.translate(_EXTENDED_ARABIC_INDIC).lower()
    folded = _PUNCTUATION.sub(" ", folded)

    # Collapse spaces in both strings with the same rule so spans stay aligned.
    chars_normalized = list(folded)
    chars_original = list(cleaned)
    if len(chars_normalized) != len(chars_original):
        raise ValueError("normalisation changed the string length")

    out_normalized: list[str] = []
    out_original: list[str] = []
    previous_space = True
    for index, char in enumerate(chars_normalized):
        if char.isspace():
            if previous_space:
                continue
            out_normalized.append(" ")
            out_original.append(" ")
            previous_space = True
            continue
        out_normalized.append(char)
        out_original.append(chars_original[index])
        previous_space = False

    return NormalizedText(
        normalized="".join(out_normalized).strip(),
        original="".join(out_original).strip(),
    )


def normalize_arabic(text: str) -> str:
    """Return just the normalised form, for matching and for logging."""
    return normalize_text(text).normalized
