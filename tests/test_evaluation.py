"""Tests for WER/CER evaluation, per-dialect breakdown, and DID metrics (Seam 5)."""

import pytest

from voxarabica.evaluation.metrics import (
    EvalRecord,
    EvaluationReport,
    evaluate_predictions,
)
from voxarabica.preprocessing.normalize import NormalizationMode
from voxarabica.router import DialectCode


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
