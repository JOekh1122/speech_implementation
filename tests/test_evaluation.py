"""Tests for WER/CER evaluation, per-dialect breakdown, and DID metrics (Seam 5)."""

import numpy as np
import pytest

from voxarabica.evaluation.benchmark import (
    BenchmarkRunResult,
    BenchmarkUtterance,
    run_ablation_benchmark,
)
from voxarabica.evaluation.metrics import (
    EvalRecord,
    EvaluationReport,
    evaluate_predictions,
)
from voxarabica.preprocessing.audio import PreparedUtterance, prepare_utterance
from voxarabica.preprocessing.normalize import NormalizationMode
from voxarabica.router import AdapterTarget, DialectCode, DialectScore


def test_computes_exact_wer_cer_and_sdi_counts_after_normalization():
    records = [
        EvalRecord(
            reference="مَسَاءُ الخَيْرِ يَا صَاحِبِي",
            hypothesis="مساء الخير يا صاحبي",
            dialect=DialectCode.EGY,
        ),
        EvalRecord(
            reference="إزيك النهاردة!",
            hypothesis="ازيك اليوم",
            dialect=DialectCode.EGY,
        ),
    ]

    report = evaluate_predictions(records, normalization=NormalizationMode.STRICT)

    assert isinstance(report, EvaluationReport)
    assert report.num_utterances == 2
    assert report.overall_wer == pytest.approx(1.0 / 6.0)
    assert report.errors.hits == 5
    assert report.errors.substitutions == 1
    assert report.errors.deletions == 0
    assert report.errors.insertions == 0
    assert 0.0 < report.overall_cer < 0.5


def test_diacritized_reference_matches_undiacritized_hypothesis_under_strict_mode():
    records = [
        EvalRecord(
            reference="فَقَالَ لَهُمْ — أَهْلاً بِكُمْ!",
            hypothesis="فقال لهم اهلا بكم",
            dialect=DialectCode.MSA,
        )
    ]

    report = evaluate_predictions(records, normalization=NormalizationMode.STRICT)

    assert report.overall_wer == 0.0
    assert report.overall_cer == 0.0


def test_insertion_heavy_hypothesis_can_exceed_100_percent_wer():
    records = [
        EvalRecord(
            reference="اهلا",
            hypothesis="اهلا وسهلا بكم جميعا",
            dialect=DialectCode.MSA,
        )
    ]

    report = evaluate_predictions(records)

    assert report.errors.insertions == 3
    assert report.overall_wer == pytest.approx(3.0)


def test_per_dialect_breakdown_and_did_macro_f1_confusion_matrix():
    records = [
        EvalRecord(
            reference="ازيك",
            hypothesis="ازيك",
            dialect=DialectCode.EGY,
            predicted_dialect=DialectCode.EGY,
        ),
        EvalRecord(
            reference="عامل ايه",
            hypothesis="عامل ايه",
            dialect=DialectCode.EGY,
            predicted_dialect=DialectCode.MOR,
        ),
        EvalRecord(
            reference="لاباس عليك",
            hypothesis="لاباس عليك يا خويا",
            dialect=DialectCode.MOR,
            predicted_dialect=DialectCode.MOR,
        ),
    ]

    report = evaluate_predictions(records)

    assert report.per_dialect[DialectCode.EGY].count == 2
    assert report.per_dialect[DialectCode.EGY].wer == pytest.approx(0.0)
    assert report.per_dialect[DialectCode.MOR].count == 1
    assert report.per_dialect[DialectCode.MOR].wer == pytest.approx(1.0)
    assert report.did_accuracy == pytest.approx(2.0 / 3.0)
    assert report.did_macro_f1 == pytest.approx(2.0 / 3.0)
    assert report.did_confusion[DialectCode.EGY][DialectCode.EGY] == 1
    assert report.did_confusion[DialectCode.EGY][DialectCode.MOR] == 1
    assert report.did_confusion[DialectCode.MOR][DialectCode.MOR] == 1


def test_empty_records_raises_value_error():
    with pytest.raises(ValueError):
        evaluate_predictions([])


def test_run_ablation_benchmark_caches_asr_and_computes_coverage():
    class _CountingDID:
        def __init__(self, name: str, probs_by_ref: dict[str, list[DialectScore]]) -> None:
            self.backend_name = name
            self._probs = probs_by_ref
            self.calls = 0

        def identify(self, utterance: PreparedUtterance) -> list[DialectScore]:
            self.calls += 1
            idx = int(round(utterance.waveform[0] * 10))
            return self._probs[str(idx)]

    class _CountingASR:
        def __init__(self) -> None:
            self.calls: list[tuple[int, AdapterTarget]] = []

        def transcribe(self, utterance: PreparedUtterance, target: AdapterTarget) -> str:
            self.calls.append((id(utterance), target))
            return "ازيك يا صاحبي"

    def _utt(tag: int) -> PreparedUtterance:
        wave = np.full(16_000, tag / 10.0, dtype=np.float32)
        return prepare_utterance(wave, 16_000)

    utterances = [
        BenchmarkUtterance(_utt(1), DialectCode.EGY, "ازيك يا صاحبي"),
        BenchmarkUtterance(_utt(2), DialectCode.MOR, "لاباس عليك"),
        BenchmarkUtterance(_utt(3), DialectCode.JOR, "كيف حالك"),
        BenchmarkUtterance(_utt(4), DialectCode.MSA, "!!! English only"),  # skipped cleanly
    ]

    did_a = _CountingDID(
        "mhubert_147",
        {
            "1": [DialectScore(DialectCode.EGY, 0.70), DialectScore(DialectCode.MSA, 0.30)],
            "2": [DialectScore(DialectCode.MOR, 0.55), DialectScore(DialectCode.EGY, 0.45)],
            "3": [DialectScore(DialectCode.JOR, 0.90), DialectScore(DialectCode.MSA, 0.10)],
        },
    )
    did_b = _CountingDID(
        "lisan_v2",
        {
            "1": [DialectScore(DialectCode.EGY, 0.85), DialectScore(DialectCode.MSA, 0.15)],
            "2": [DialectScore(DialectCode.MOR, 0.80), DialectScore(DialectCode.ALG, 0.20)],
            "3": [DialectScore(DialectCode.JOR, 0.88), DialectScore(DialectCode.PAL, 0.12)],
        },
    )
    asr = _CountingASR()
    thresholds = (0.0, 0.50, 0.65, 0.75, 0.85)

    results = run_ablation_benchmark(
        utterances,
        asr=asr,
        did_backends={"mhubert": did_a, "lisan_v2": did_b},
        available_adapters={
            AdapterTarget.MSA,
            AdapterTarget.EGY,
            AdapterTarget.MOR,
            AdapterTarget.GLF,
            AdapterTarget.POOLED,
        },
        thresholds=thresholds,
        include_mms=True,
    )

    assert "zero_shot_whisper" in results
    assert "zero_shot_mms" in results
    assert "msa_only_lora" in results
    assert "pooled_lora" in results
    assert isinstance(results["pooled_lora"], BenchmarkRunResult)
    assert results["pooled_lora"].report.num_utterances == 3

    # Each DID backend runs once per valid utterance, never per tau
    assert did_a.calls == 3
    assert did_b.calls == 3

    # Each (utterance, AdapterTarget) is transcribed at most once across all configs and taus
    assert len(asr.calls) == len(set(asr.calls))
    assert any(t is AdapterTarget.ZERO_SHOT_WHISPER for _, t in asr.calls)
    assert any(t is AdapterTarget.ZERO_SHOT_MMS for _, t in asr.calls)

    # Coverage stays in [0, 1] and decreases monotonically as threshold rises
    covs = [results[f"pipeline_mhubert_tau_{t:.2f}"].specialist_coverage for t in thresholds]
    assert all(c is not None and 0.0 <= c <= 1.0 for c in covs)
    assert covs == sorted(covs, reverse=True)
    # For did_a: EGY@0.70, MOR@0.55, JOR@0.90 (uncovered) -> at tau=0.65 only EGY (1/3) uses specialist
    assert results["pipeline_mhubert_tau_0.65"].specialist_coverage == pytest.approx(1.0 / 3.0)
