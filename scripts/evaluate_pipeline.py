"""Full Phase 2 ablation benchmark: Zero-Shot, MSA-only, Pooled, Pipeline A, Pipeline B."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from voxarabica.asr.whisper_lora import DecodingConfig, WhisperLoraRecognizer
from voxarabica.did.models import LisanV2DialectIdentifier, MHubertDialectIdentifier
from voxarabica.evaluation.metrics import EvalRecord, EvaluationReport, evaluate_predictions
from voxarabica.preprocessing.audio import prepare_utterance
from voxarabica.preprocessing.normalize import NormalizationMode
from voxarabica.router import (
    AdapterTarget,
    DialectCode,
    DialectIdentifier,
    DialectRouter,
    RoutingMode,
    canonicalize_dialect,
)


class _DummyDID:
    backend_name = "none"

    def identify(self, utterance: Any) -> list[Any]:
        return []


def _discover_adapters(adapters_root: Path) -> dict[AdapterTarget, Path]:
    found: dict[AdapterTarget, Path] = {}
    for target in (
        AdapterTarget.MSA,
        AdapterTarget.EGY,
        AdapterTarget.MOR,
        AdapterTarget.GLF,
        AdapterTarget.POOLED,
    ):
        cand = adapters_root / target.value / "adapter"
        if not cand.exists():
            cand = adapters_root / target.value
        if cand.exists():
            found[target] = cand
    return found


def _evaluate_configuration(
    dataset: Any,
    *,
    asr: WhisperLoraRecognizer,
    router: DialectRouter,
    did: DialectIdentifier,
    mode: RoutingMode,
    manual_dialect: DialectCode | None = None,
) -> tuple[EvaluationReport, float]:
    records: list[EvalRecord] = []
    total_infer_sec = 0.0
    total_audio_sec = 0.0

    for row in dataset:
        audio = row["audio"]
        arr = np.asarray(audio["array"], dtype=np.float32)
        sr = int(audio["sampling_rate"])
        prep = prepare_utterance(arr, sr)
        total_audio_sec += prep.duration_sec

        t0 = time.perf_counter()
        if mode is RoutingMode.MANUAL and manual_dialect is None:
            # Explicit pooled/zero-shot baseline without DID routing
            target = (
                AdapterTarget.POOLED
                if AdapterTarget.POOLED in asr.adapter_paths
                else AdapterTarget.ZERO_SHOT_WHISPER
            )
            hyp = asr.transcribe(prep, target)
            pred_dialect = None
        else:
            res = router.route(
                prep,
                did=did,
                asr=asr,
                mode=mode,
                manual_dialect=manual_dialect,
                normalization=NormalizationMode.STRICT,
            )
            hyp = res.transcript
            pred_dialect = res.detected_dialect
        total_infer_sec += time.perf_counter() - t0

        dialect = canonicalize_dialect(str(row["dialect"]))
        ref = str(row.get("text") or row.get("transcription") or "")
        if not ref.strip():
            continue
        records.append(
            EvalRecord(
                reference=ref,
                hypothesis=hyp,
                dialect=dialect,
                predicted_dialect=pred_dialect,
            )
        )

    report = evaluate_predictions(records, normalization=NormalizationMode.STRICT)
    rtf = total_infer_sec / max(1e-6, total_audio_sec)
    return report, rtf


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VoxArabica++ ablation & threshold sweep.")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Saved Casablanca/test Dataset.")
    parser.add_argument("--adapters-dir", type=Path, default=Path("checkpoints/asr_lora"))
    parser.add_argument("--did-checkpoint", type=Path, default=Path("checkpoints/did_mhubert147/best"))
    parser.add_argument("--base-model", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--max-samples", type=int, default=0, help="0 = evaluate full dataset.")
    args = parser.parse_args()

    from datasets import load_from_disk

    ds = load_from_disk(str(args.dataset_dir))
    if hasattr(ds, "keys") and "test" in ds:
        ds = ds["test"]
    if args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    adapters = _discover_adapters(args.adapters_dir)
    asr = WhisperLoraRecognizer(
        base_model_id=args.base_model,
        adapter_paths=adapters,
        decoding=DecodingConfig(strategy="beam", num_beams=5),
    )

    dummy_did = _DummyDID()
    mhubert_id = str(args.did_checkpoint) if args.did_checkpoint.exists() else "utter-project/mhubert-147"
    did_a = MHubertDialectIdentifier(model_id=mhubert_id)
    did_b = LisanV2DialectIdentifier()

    runs: dict[str, tuple[EvaluationReport, float]] = {}
    runs["zero_shot_whisper"] = _evaluate_configuration(
        ds,
        asr=WhisperLoraRecognizer(base_model_id=args.base_model, adapter_paths={}),
        router=DialectRouter(),
        did=dummy_did,  # type: ignore[arg-type]
        mode=RoutingMode.MANUAL,
        manual_dialect=None,
    )
    if AdapterTarget.MSA in adapters:
        runs["msa_only_lora"] = _evaluate_configuration(
            ds,
            asr=asr,
            router=DialectRouter(),
            did=dummy_did,  # type: ignore[arg-type]
            mode=RoutingMode.MANUAL,
            manual_dialect=DialectCode.MSA,
        )
    if AdapterTarget.POOLED in adapters:
        runs["pooled_lora"] = _evaluate_configuration(
            ds,
            asr=asr,
            router=DialectRouter(confidence_threshold=1.01),
            did=dummy_did,  # type: ignore[arg-type]
            mode=RoutingMode.AUTO,
        )

    for tau in (0.0, 0.50, 0.65, 0.75, 0.85):
        runs[f"pipeline_a_mhubert_tau_{tau:.2f}"] = _evaluate_configuration(
            ds, asr=asr, router=DialectRouter(confidence_threshold=tau), did=did_a, mode=RoutingMode.AUTO
        )
        runs[f"pipeline_b_lisan_v2_tau_{tau:.2f}"] = _evaluate_configuration(
            ds, asr=asr, router=DialectRouter(confidence_threshold=tau), did=did_b, mode=RoutingMode.AUTO
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_payload: dict[str, Any] = {}
    md_lines = [
        "# VoxArabica++ Quantitative Evaluation Summary",
        "",
        "| System Configuration | Utterances | Overall WER | Overall CER | DID Accuracy | DID Macro-F1 | RTF |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for name, (rep, rtf) in runs.items():
        summary_payload[name] = {
            "num_utterances": rep.num_utterances,
            "overall_wer": rep.overall_wer,
            "overall_cer": rep.overall_cer,
            "errors": asdict(rep.errors),
            "did_accuracy": rep.did_accuracy,
            "did_macro_f1": rep.did_macro_f1,
            "rtf": rtf,
            "per_dialect": {
                d.value: {
                    "count": m.count,
                    "wer": m.wer,
                    "cer": m.cer,
                    "errors": asdict(m.errors),
                }
                for d, m in rep.per_dialect.items()
            },
        }
        acc_str = f"{rep.did_accuracy:.3f}" if rep.did_accuracy is not None else "—"
        f1_str = f"{rep.did_macro_f1:.3f}" if rep.did_macro_f1 is not None else "—"
        md_lines.append(
            f"| `{name}` | {rep.num_utterances} | {rep.overall_wer:.4f} | {rep.overall_cer:.4f} | {acc_str} | {f1_str} | {rtf:.3f} |"
        )

    (args.output_dir / "evaluation_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    (args.output_dir / "evaluation_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote evaluation results to {args.output_dir}")


if __name__ == "__main__":
    main()
