"""Tests for Dialect Code normalization and Confidence-Gated Dialect Router (Seam 3)."""

import numpy as np
import pytest

from voxarabica.preprocessing.audio import PreparedUtterance, prepare_utterance
from voxarabica.preprocessing.normalize import NormalizationMode
from voxarabica.router import (
    AdapterTarget,
    DialectCode,
    DialectRouter,
    DialectScore,
    RoutingMode,
    TranscriptionResult,
    canonicalize_dialect,
)


class FakeDID:
    """Fake DialectIdentifier returning fixed sorted dialect scores."""

    def __init__(self, scores: list[DialectScore], backend_name: str = "fake_did") -> None:
        self.backend_name = backend_name
        self._scores = scores
        self.calls = 0

    def identify(self, utterance: PreparedUtterance) -> list[DialectScore]:
        self.calls += 1
        return list(self._scores)


class FakeASR:
    """Fake SpeechRecognizer returning target-tagged Arabic transcripts."""

    def __init__(self, outputs: dict[AdapterTarget, str] | None = None) -> None:
        self._outputs = outputs or {}
        self.calls: list[AdapterTarget] = []

    def transcribe(self, utterance: PreparedUtterance, target: AdapterTarget) -> str:
        self.calls.append(target)
        return self._outputs.get(target, f"مرحبا من {target.value} meeting")


def _speech_utterance() -> PreparedUtterance:
    return prepare_utterance(np.ones(16_000, dtype=np.float32), 16_000)


@pytest.mark.parametrize(
    ("raw_label", "expected"),
    [
        ("MSA", DialectCode.MSA),
        ("Egyptian", DialectCode.EGY),
        ("egy", DialectCode.EGY),
        ("Moroccan", DialectCode.MOR),
        ("Moroccon", DialectCode.MOR),
        ("IRA", DialectCode.IRQ),
        ("Iraqi", DialectCode.IRQ),
        ("Emirati", DialectCode.UAE),
        ("Saudi", DialectCode.KSA),
        ("BAH", DialectCode.BAH),
        ("tun", DialectCode.TUN),
        ("Algeria", DialectCode.ALG),
        ("Egypt", DialectCode.EGY),
        ("UAE", DialectCode.UAE),
        ("United Arab Emirates", DialectCode.UAE),
        ("Jordan", DialectCode.JOR),
        ("Mauritania", DialectCode.MAU),
        ("Morocco", DialectCode.MOR),
        ("Palestine", DialectCode.PAL),
        ("Yemen", DialectCode.YEM),
        ("Bahrain", DialectCode.BAH),
        ("Iraq", DialectCode.IRQ),
        ("Saudi Arabia", DialectCode.KSA),
        ("Kuwait", DialectCode.KUW),
        ("Lebanon", DialectCode.LEB),
        ("Libya", DialectCode.LIB),
        ("Oman", DialectCode.OMA),
        ("Qatar", DialectCode.QAT),
        ("Sudan", DialectCode.SUD),
        ("Syria", DialectCode.SYR),
        ("Tunisia", DialectCode.TUN),
    ],
)
def test_canonicalizes_voxarabica_and_lisan_v2_labels(raw_label: str, expected: DialectCode):
    assert canonicalize_dialect(raw_label) is expected


def test_unknown_dialect_label_raises_value_error():
    with pytest.raises(ValueError):
        canonicalize_dialect("klingon")


def test_auto_routes_confident_specialist():
    did = FakeDID([DialectScore(DialectCode.EGY, 0.82), DialectScore(DialectCode.MSA, 0.18)])
    asr = FakeASR({AdapterTarget.EGY: "إزيك يا صاحبي!"})
    router = DialectRouter(confidence_threshold=0.65)

    res = router.route(_speech_utterance(), did=did, asr=asr)

    assert isinstance(res, TranscriptionResult)
    assert res.selected_target is AdapterTarget.EGY
    assert res.detected_dialect is DialectCode.EGY
    assert res.used_fallback is False
    assert res.transcript == "ازيك يا صاحبي"
    assert asr.calls == [AdapterTarget.EGY]


def test_auto_routes_exact_confidence_threshold_boundary_to_specialist():
    did = FakeDID([DialectScore(DialectCode.EGY, 0.65), DialectScore(DialectCode.MOR, 0.35)])
    asr = FakeASR({AdapterTarget.EGY: "تمام"})
    router = DialectRouter(confidence_threshold=0.65)

    res = router.route(_speech_utterance(), did=did, asr=asr)

    assert res.selected_target is AdapterTarget.EGY
    assert res.used_fallback is False


def test_auto_falls_back_to_pooled_below_confidence_gate():
    did = FakeDID([DialectScore(DialectCode.EGY, 0.64), DialectScore(DialectCode.MOR, 0.36)])
    asr = FakeASR()
    router = DialectRouter(confidence_threshold=0.65)

    res = router.route(_speech_utterance(), did=did, asr=asr)

    assert res.selected_target is AdapterTarget.POOLED
    assert res.used_fallback is True
    assert asr.calls == [AdapterTarget.POOLED]


def test_auto_routes_gulf_dialects_to_glf_specialist_and_uncovered_to_pooled():
    router = DialectRouter(confidence_threshold=0.65)

    gulf_res = router.route(
        _speech_utterance(),
        did=FakeDID([DialectScore(DialectCode.KSA, 0.80)]),
        asr=FakeASR({AdapterTarget.GLF: "شلونك"}),
    )
    assert gulf_res.selected_target is AdapterTarget.GLF
    assert gulf_res.used_fallback is False

    jor_res = router.route(
        _speech_utterance(),
        did=FakeDID([DialectScore(DialectCode.JOR, 0.91)]),
        asr=FakeASR({AdapterTarget.POOLED: "كيف حالك"}),
    )
    assert jor_res.selected_target is AdapterTarget.POOLED
    assert jor_res.used_fallback is True


def test_manual_mode_skips_did_and_routes_directly():
    did = FakeDID([DialectScore(DialectCode.MSA, 0.99)])
    asr = FakeASR({AdapterTarget.MOR: "لاباس عليك"})
    router = DialectRouter()

    res = router.route(
        _speech_utterance(),
        did=did,
        asr=asr,
        mode=RoutingMode.MANUAL,
        manual_dialect=DialectCode.MOR,
    )

    assert did.calls == 0
    assert res.selected_target is AdapterTarget.MOR
    assert res.detected_dialect is DialectCode.MOR
    assert res.transcript == "لاباس عليك"


def test_other_mode_runs_did_pooled_and_zero_shot_comparisons():
    did = FakeDID([DialectScore(DialectCode.JOR, 0.88), DialectScore(DialectCode.PAL, 0.12)])
    asr = FakeASR({
        AdapterTarget.POOLED: "كيف حالك",
        AdapterTarget.ZERO_SHOT_WHISPER: "كيف حالك؟",
        AdapterTarget.ZERO_SHOT_MMS: "كيف خالك",
    })
    router = DialectRouter()

    res = router.route(_speech_utterance(), did=did, asr=asr, mode=RoutingMode.OTHER)

    assert did.calls == 1
    assert res.selected_target is AdapterTarget.POOLED
    assert res.transcript == "كيف حالك"
    assert res.alternative_transcripts == {
        AdapterTarget.ZERO_SHOT_WHISPER: "كيف حالك",
        AdapterTarget.ZERO_SHOT_MMS: "كيف خالك",
    }


def test_silence_utterance_skips_did_and_asr():
    did = FakeDID([DialectScore(DialectCode.MSA, 1.0)])
    asr = FakeASR()
    silence = PreparedUtterance(
        waveform=np.array([], dtype=np.float32),
        sample_rate=16_000,
        duration_sec=0.0,
        is_speech=False,
        asr_chunks=[],
        did_windows=[],
    )

    res = DialectRouter().route(silence, did=did, asr=asr)

    assert did.calls == 0
    assert asr.calls == []
    assert res.transcript == ""


def test_normalization_mode_toggle_controls_latin_preservation():
    did = FakeDID([DialectScore(DialectCode.EGY, 0.90)])
    asr = FakeASR({AdapterTarget.EGY: "عندي meeting في Cairo!"})
    router = DialectRouter()

    strict_res = router.route(_speech_utterance(), did=did, asr=asr, normalization=NormalizationMode.STRICT)
    cs_res = router.route(
        _speech_utterance(), did=did, asr=asr, normalization=NormalizationMode.CODE_SWITCHING
    )

    assert strict_res.transcript == "عندي في"
    assert cs_res.transcript == "عندي meeting في Cairo"
