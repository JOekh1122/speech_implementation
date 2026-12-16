"""Tests for the shared Arabic Normalization Policy (Seam 1)."""

import pytest

from voxarabica.preprocessing.normalize import NormalizationMode, normalize_arabic


def test_strict_mode_strips_tashkeel_tatweel_and_normalizes_alefs():
    raw = "فَقَالَ لَهُمْ — فـإِذَا النُّجُومُ طُمِسَتْ آأإٱ"
    assert normalize_arabic(raw, mode=NormalizationMode.STRICT) == "فقال لهم فاذا النجوم طمست اااا"


def test_strict_mode_preserves_standalone_hamza_and_percent_at_signs():
    raw = "مساء الخير! @123 بنسبة ٥٠%، أهلاً بكم؟"
    assert normalize_arabic(raw, mode=NormalizationMode.STRICT) == "مساء الخير @123 بنسبة 50% اهلا بكم"


def test_strict_mode_converts_eastern_and_extended_arabic_numerals():
    raw = "عام ٢٠٢٥ وعدد ١٢٣٤٥٦٧٨٩٠ و ۰۱۲۳"
    assert normalize_arabic(raw, mode=NormalizationMode.STRICT) == "عام 2025 وعدد 1234567890 و 0123"


def test_strict_mode_removes_latin_characters_and_collapses_whitespace():
    raw = "  أنا رايح الـ meeting   في   Cairo  الساعة ٣  "
    assert normalize_arabic(raw, mode=NormalizationMode.STRICT) == "انا رايح ال في الساعة 3"


def test_code_switching_mode_preserves_latin_tokens_and_still_normalizes_arabic():
    raw = "أنا رايح الـ meeting في Cairo! بنسبة ٥٠% @team"
    assert (
        normalize_arabic(raw, mode=NormalizationMode.CODE_SWITCHING)
        == "انا رايح ال meeting في Cairo بنسبة 50% @team"
    )


def test_handles_empty_and_punctuation_only_strings():
    assert normalize_arabic("   ... ؟ ! ، ؛  ") == ""
    assert normalize_arabic("") == ""


def test_invalid_mode_raises_value_error():
    with pytest.raises(ValueError):
        normalize_arabic("مرحبا", mode="unknown")  # type: ignore[arg-type]
