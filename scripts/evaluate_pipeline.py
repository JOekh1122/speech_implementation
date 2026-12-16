"""Full Phase 2 ablation benchmark: Zero-Shot, MSA-only, Pooled, Pipeline A, Pipeline B."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np

from voxarabica.asr.whisper_lora import DecodingConfig, WhisperLoraRecognizer
from voxarabica.data.splits import stratified_sample_indices
from voxarabica.did.models import LisanV2DialectIdentifier, MHubertDialectIdentifier
from voxarabica.evaluation.benchmark import BenchmarkUtterance, run_ablation_benchmark
from voxarabica.preprocessing.audio import prepare_utterance
from voxarabica.router import AdapterTarget, canonicalize_dialect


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VoxArabica++ ablation & threshold sweep.")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Saved Casablanca/test Dataset.")
    parser.add_argument("--adapters-dir", type=Path, default=Path("checkpoints/asr_lora"))
    parser.add_argument("--did-checkpoint", type=Path, default=Path("checkpoints/did_mhubert147/best"))
    parser.add_argument(
        "--require-did-checkpoint",
        action="store_true",
        help="Fail fast instead of falling back to untuned mHuBERT-147 if --did-checkpoint is missing.",
    )
    parser.add_argument("--base-model", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--max-utterances",
        "--max-samples",
        dest="max_utterances",
        type=int,
        default=0,
        help="0 = evaluate full dataset; >0 uses stratified subsampling across dialects.",
    )
    parser.add_argument(
        "--include-mms",
        action="store_true",
        help="Also run facebook/mms-1b-all zero-shot baseline (requires ~4 GB download/VRAM).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import load_from_disk

    ds = load_from_disk(str(args.dataset_dir))
    if hasattr(ds, "keys") and "test" in ds:
        ds = ds["test"]
    if args.max_utterances > 0 and args.max_utterances < len(ds):
        labels = [str(canonicalize_dialect(str(d)).value) for d in ds["dialect"]]
        indices = stratified_sample_indices(labels, args.max_utterances, seed=args.seed)
        ds = ds.select(indices)

    utterances: list[BenchmarkUtterance] = []
    for row in ds:
        ref = str(row.get("text") or row.get("transcription") or "")
        if not ref.strip():
            continue
        audio = row["audio"]
        prep = prepare_utterance(
            np.asarray(audio["array"], dtype=np.float32),
            int(audio["sampling_rate"]),
        )
        utterances.append(
            BenchmarkUtterance(
                utterance=prep,
                dialect=canonicalize_dialect(str(row["dialect"])),
                reference=ref,
            )
        )

    adapters = _discover_adapters(args.adapters_dir)
    asr = WhisperLoraRecognizer(
        base_model_id=args.base_model,
        adapter_paths=adapters,
        decoding=DecodingConfig(strategy="beam", num_beams=5),
        enable_mms=args.include_mms,
    )

    if args.did_checkpoint.exists():
        mhubert_id = str(args.did_checkpoint)
        print(f"Loaded trained mHuBERT DID checkpoint from: {mhubert_id}", flush=True)
    else:
        if args.require_did_checkpoint:
            raise FileNotFoundError(
                f"Required DID checkpoint not found: {args.did_checkpoint}"
            )
        print(
            f"[WARNING] DID checkpoint not found at {args.did_checkpoint}; "
            "falling back to base 'utter-project/mhubert-147'.",
            flush=True,
        )
        mhubert_id = "utter-project/mhubert-147"

    did_backends = {
        "a_mhubert": MHubertDialectIdentifier(model_id=mhubert_id),
        "b_lisan_v2": LisanV2DialectIdentifier(),
    }

    runs = run_ablation_benchmark(
        utterances,
        asr=asr,
        did_backends=did_backends,
        available_adapters=set(adapters.keys()),
        include_mms=args.include_mms,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_payload: dict[str, Any] = {}
    md_lines = [
        "# VoxArabica++ Quantitative Evaluation Summary",
        "",
        "| System Configuration | Utterances | Overall WER | Overall CER | DID Accuracy | DID Macro-F1 | Specialist Coverage | RTF |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for name, res in runs.items():
        rep = res.report
        summary_payload[name] = {
            "num_utterances": rep.num_utterances,
            "overall_wer": rep.overall_wer,
            "overall_cer": rep.overall_cer,
            "errors": asdict(rep.errors),
            "did_accuracy": rep.did_accuracy,
            "did_macro_f1": rep.did_macro_f1,
            "specialist_coverage": res.specialist_coverage,
            "rtf": res.rtf,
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
        cov_str = f"{res.specialist_coverage:.1%}" if res.specialist_coverage is not None else "—"
        md_lines.append(
            f"| `{name}` | {rep.num_utterances} | {rep.overall_wer:.4f} | {rep.overall_cer:.4f} | "
            f"{acc_str} | {f1_str} | {cov_str} | {res.rtf:.3f} |"
        )

    (args.output_dir / "evaluation_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    (args.output_dir / "evaluation_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote evaluation results to {args.output_dir}")


if __name__ == "__main__":
    main()
