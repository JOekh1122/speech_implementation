"""Cached multi-configuration ASR/DID ablation and Confidence Gate threshold sweep."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Mapping, Sequence

from voxarabica.evaluation.metrics import EvalRecord, EvaluationReport, evaluate_predictions
from voxarabica.preprocessing.audio import PreparedUtterance
from voxarabica.preprocessing.normalize import NormalizationMode, normalize_arabic
from voxarabica.router import (
    DEFAULT_SPECIALIST_MAP,
    AdapterTarget,
    DialectCode,
    DialectIdentifier,
    DialectScore,
    SpeechRecognizer,
)


@dataclass(frozen=True)
class BenchmarkUtterance:
    """Prepared speech utterance paired with ground-truth dialect and reference text."""

    utterance: PreparedUtterance
    dialect: DialectCode
    reference: str


@dataclass(frozen=True)
class BenchmarkRunResult:
    """Single configuration result from run_ablation_benchmark."""

    report: EvaluationReport
    rtf: float
    specialist_coverage: float | None = None


def run_ablation_benchmark(
    utterances: Sequence[BenchmarkUtterance],
    *,
    asr: SpeechRecognizer,
    did_backends: Mapping[str, DialectIdentifier],
    available_adapters: set[AdapterTarget] | Sequence[AdapterTarget],
    thresholds: Sequence[float] = (0.0, 0.50, 0.65, 0.75, 0.85),
    include_mms: bool = False,
    specialist_map: Mapping[DialectCode, AdapterTarget] = DEFAULT_SPECIALIST_MAP,
    normalization: NormalizationMode = NormalizationMode.STRICT,
) -> dict[str, BenchmarkRunResult]:
    """Run all ASR/DID baselines and tau sweeps, caching DID and ASR calls per utterance."""
    for tau in thresholds:
        if not 0.0 <= tau <= 1.0:
            raise ValueError(f"Threshold must lie in [0.0, 1.0], got {tau!r}")

    valid = [
        u for u in utterances if normalize_arabic(u.reference, mode=normalization)
    ]
    if not valid:
        raise ValueError("No valid utterances remain after reference normalization")

    available_set = set(available_adapters)
    total_audio_sec = max(1e-6, sum(u.utterance.duration_sec for u in valid))

    # 1. Run each DID backend once per valid utterance.
    did_cache: dict[str, list[tuple[list[DialectScore], float]]] = {}
    for did_name, did in did_backends.items():
        per_utt: list[tuple[list[DialectScore], float]] = []
        for item in valid:
            t0 = time.perf_counter()
            ranked = sorted(did.identify(item.utterance), key=lambda s: s.probability, reverse=True)
            per_utt.append((ranked, time.perf_counter() - t0))
        did_cache[did_name] = per_utt

    # 2. Lazily cache ASR transcriptions keyed by (utterance_idx, AdapterTarget).
    asr_cache: dict[tuple[int, AdapterTarget], tuple[str, float]] = {}

    def _get_hyp(idx: int, target: AdapterTarget) -> tuple[str, float]:
        key = (idx, target)
        if key not in asr_cache:
            t0 = time.perf_counter()
            raw = asr.transcribe(valid[idx].utterance, target)
            asr_cache[key] = (raw, time.perf_counter() - t0)
        return asr_cache[key]

    def _eval_fixed(target: AdapterTarget) -> BenchmarkRunResult:
        records: list[EvalRecord] = []
        infer_sec = 0.0
        for idx, item in enumerate(valid):
            hyp, dt = _get_hyp(idx, target)
            infer_sec += dt
            records.append(EvalRecord(reference=item.reference, hypothesis=hyp, dialect=item.dialect))
        return BenchmarkRunResult(
            report=evaluate_predictions(records, normalization=normalization),
            rtf=infer_sec / total_audio_sec,
            specialist_coverage=None,
        )

    results: dict[str, BenchmarkRunResult] = {
        "zero_shot_whisper": _eval_fixed(AdapterTarget.ZERO_SHOT_WHISPER),
    }
    if include_mms:
        results["zero_shot_mms"] = _eval_fixed(AdapterTarget.ZERO_SHOT_MMS)
    if AdapterTarget.MSA in available_set:
        results["msa_only_lora"] = _eval_fixed(AdapterTarget.MSA)
    if AdapterTarget.POOLED in available_set:
        results["pooled_lora"] = _eval_fixed(AdapterTarget.POOLED)

    fallback_target = (
        AdapterTarget.POOLED
        if AdapterTarget.POOLED in available_set
        else AdapterTarget.ZERO_SHOT_WHISPER
    )

    for did_name, cached_preds in did_cache.items():
        for tau in thresholds:
            records: list[EvalRecord] = []
            infer_sec = 0.0
            specialist_hits = 0
            for idx, item in enumerate(valid):
                ranked, did_dt = cached_preds[idx]
                top1 = ranked[0] if ranked else None
                detected = top1.dialect if top1 is not None else None
                cand = (
                    specialist_map.get(top1.dialect)
                    if top1 is not None and top1.probability >= tau
                    else None
                )
                if cand is not None and cand in available_set:
                    target = cand
                    specialist_hits += 1
                else:
                    target = fallback_target
                hyp, asr_dt = _get_hyp(idx, target)
                infer_sec += did_dt + asr_dt
                records.append(
                    EvalRecord(
                        reference=item.reference,
                        hypothesis=hyp,
                        dialect=item.dialect,
                        predicted_dialect=detected,
                    )
                )
            key = f"pipeline_{did_name}_tau_{tau:.2f}"
            results[key] = BenchmarkRunResult(
                report=evaluate_predictions(records, normalization=normalization),
                rtf=infer_sec / total_audio_sec,
                specialist_coverage=specialist_hits / len(valid),
            )

    return results
