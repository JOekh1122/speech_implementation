"""Shared Arabic text Normalization Policy (Strict VoxArabica vs. Code-Switching)."""

from __future__ import annotations

from enum import Enum
import re
import unicodedata


class NormalizationMode(str, Enum):
    """Controls whether Latin scripts are stripped or preserved during normalization."""

    STRICT = "strict"
    CODE_SWITCHING = "code_switching"


_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_ALEF_TRANS = str.maketrans({
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
})
_DIGITS_TRANS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)
_LATIN_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]+")
_WHITESPACE_RE = re.compile(r"\s+")
_PRESERVED_PUNCT = frozenset({"%", "@"})


def normalize_arabic(
    text: str,
    mode: NormalizationMode = NormalizationMode.STRICT,
) -> str:
    """Normalize Arabic text consistently across training, inference, and evaluation."""
    if not isinstance(mode, NormalizationMode):
        raise ValueError(f"Unsupported normalization mode: {mode!r}")
    if not text:
        return ""

    cleaned = _DIACRITICS_RE.sub("", text)
    cleaned = cleaned.translate(_ALEF_TRANS).translate(_DIGITS_TRANS)
    cleaned = "".join(
        " "
        if (unicodedata.category(ch).startswith("P") and ch not in _PRESERVED_PUNCT)
        else ch
        for ch in cleaned
    )
    if mode is NormalizationMode.STRICT:
        cleaned = _LATIN_RE.sub(" ", cleaned)

    return _WHITESPACE_RE.sub(" ", cleaned).strip()
