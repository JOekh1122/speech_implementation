"""Evaluation metrics: WER, CER, S/D/I error breakdown, and DID Macro-F1."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import jiwer

from voxarabica.preprocessing.normalize import NormalizationMode, normalize_arabic
from voxarabica.router import DialectCode


@dataclass(frozen=True)
class EvalRecord:
    """Single ground-truth vs. predicted Utterance record for evaluation."""

    reference: str
    hypothesis: str
    dialect: DialectCode
    predicted_dialect: DialectCode | None = None


@dataclass(frozen=True)
class ErrorCounts:
    """Word-level edit counts from jiwer alignment."""

    hits: int
    substitutions: int
    deletions: int
    insertions: int


@dataclass(frozen=True)
class DialectMetrics:
    """ASR error metrics for a single Dialect Code."""

    count: int
    wer: float
    cer: float
    errors: ErrorCounts


@dataclass(frozen=True)
class EvaluationReport:
    """Full corpus evaluation report across ASR and optional DID predictions."""

    num_utterances: int
    overall_wer: float
    overall_cer: float
    errors: ErrorCounts
    per_dialect: dict[DialectCode, DialectMetrics]
    did_accuracy: float | None
    did_macro_f1: float | None
    did_confusion: dict[DialectCode, dict[DialectCode, int]]


def _compute_asr_metrics(refs: list[str], hyps: list[str]) -> tuple[float, float, ErrorCounts]:
    word_out = jiwer.process_words(refs, hyps)
    cer_val = float(jiwer.cer(refs, hyps))
    counts = ErrorCounts(
        hits=int(word_out.hits),
        substitutions=int(word_out.substitutions),
        deletions=int(word_out.deletions),
        insertions=int(word_out.insertions),
    )
    return float(word_out.wer), cer_val, counts


def _compute_did_metrics(
    records: Sequence[EvalRecord],
) -> tuple[float | None, float | None, dict[DialectCode, dict[DialectCode, int]]]:
    labeled = [r for r in records if r.predicted_dialect is not None]
    if not labeled:
        return None, None, {}

    confusion: dict[DialectCode, dict[DialectCode, int]] = defaultdict(lambda: defaultdict(int))
    correct = 0
    labels: set[DialectCode] = set()
    for rec in labeled:
        assert rec.predicted_dialect is not None
        confusion[rec.dialect][rec.predicted_dialect] += 1
        labels.add(rec.dialect)
        labels.add(rec.predicted_dialect)
        if rec.dialect is rec.predicted_dialect:
            correct += 1

    f1_scores: list[float] = []
    for label in sorted(labels, key=lambda d: d.value):
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in labels if other is not label)
        fn = sum(confusion[label][other] for other in labels if other is not label)
        denom = 2 * tp + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0 else 0.0)

    accuracy = correct / len(labeled)
    macro_f1 = sum(f1_scores) / len(f1_scores)
    return accuracy, macro_f1, {k: dict(v) for k, v in confusion.items()}


def evaluate_predictions(
    records: Sequence[EvalRecord],
    *,
    normalization: NormalizationMode = NormalizationMode.STRICT,
) -> EvaluationReport:
    """Compute overall and per-dialect WER/CER/S-D-I plus optional DID Macro-F1."""
    if not records:
        raise ValueError("Cannot evaluate an empty list of records")

    refs: list[str] = []
    hyps: list[str] = []
    by_dialect: dict[DialectCode, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))

    for rec in records:
        norm_ref = normalize_arabic(rec.reference, mode=normalization)
        norm_hyp = normalize_arabic(rec.hypothesis, mode=normalization)
        if not norm_ref:
            raise ValueError(
                f"Reference normalized to empty string for dialect {rec.dialect.value!r}: {rec.reference!r}"
            )
        refs.append(norm_ref)
        hyps.append(norm_hyp)
        d_refs, d_hyps = by_dialect[rec.dialect]
        d_refs.append(norm_ref)
        d_hyps.append(norm_hyp)

    overall_wer, overall_cer, overall_errors = _compute_asr_metrics(refs, hyps)
    per_dialect: dict[DialectCode, DialectMetrics] = {}
    for dialect, (d_refs, d_hyps) in by_dialect.items():
        d_wer, d_cer, d_errors = _compute_asr_metrics(d_refs, d_hyps)
        per_dialect[dialect] = DialectMetrics(
            count=len(d_refs),
            wer=d_wer,
            cer=d_cer,
            errors=d_errors,
        )

    did_acc, did_f1, confusion = _compute_did_metrics(records)
    return EvaluationReport(
        num_utterances=len(records),
        overall_wer=overall_wer,
        overall_cer=overall_cer,
        errors=overall_errors,
        per_dialect=per_dialect,
        did_accuracy=did_acc,
        did_macro_f1=did_f1,
        did_confusion=confusion,
    )
