"""CLI to stream compact Parquet subsets from open HuggingFace Arabic corpora.

Designed to run inside Cloud GPU environments (Colab/Kaggle) so full ~300 GB repos
are never downloaded to the local machine.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

from voxarabica.data.splits import (
    assign_speaker_disjoint_splits,
    build_balanced_pool,
    cap_by_duration,
    stream_adi20,
    stream_casablanca_benchmark,
    stream_fleurs_ar,
    stream_masc,
    stream_sada22,
)
from voxarabica.preprocessing.normalize import NormalizationMode, normalize_arabic
from voxarabica.router import canonicalize_dialect


def _extract_duration_sec(row: dict[str, Any]) -> float:
    if "duration" in row and row["duration"] is not None:
        return float(row["duration"])
    audio = row.get("audio")
    if isinstance(audio, dict) and "array" in audio and "sampling_rate" in audio:
        return float(len(audio["array"])) / float(audio["sampling_rate"])
    return 5.0


def _collect_stream(
    stream: Any,
    *,
    max_hours: float,
    dialect_label: str | None = None,
    text_key: str = "text",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    acc_sec = 0.0
    target_sec = max_hours * 3600.0
    for idx, row in enumerate(stream):
        dur = _extract_duration_sec(row)
        raw_dialect = row.get("dialect") or dialect_label or "MSA"
        try:
            canon = canonicalize_dialect(str(raw_dialect)).value
        except ValueError:
            continue
        text = str(row.get(text_key) or row.get("transcription") or "")
        if text_key and not text:
            continue
        rows.append({
            "id": str(row.get("id", idx)),
            "dialect": canon,
            "speaker_id": str(row.get("speaker_id") or row.get("channel") or f"spk_{idx}"),
            "duration_sec": dur,
            "text": normalize_arabic(text, mode=NormalizationMode.STRICT) if text else "",
            "audio": row["audio"],
        })
        acc_sec += dur
        if acc_sec >= target_sec:
            break
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compact streamed VoxArabica++ subsets.")
    parser.add_argument("--task", choices=["did", "asr_specialists", "asr_pooled", "casablanca_eval"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hours-per-dialect", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import Dataset, DatasetDict

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "did":
        by_dialect: dict[str, list[dict[str, Any]]] = defaultdict(list)
        target_total_sec = args.hours_per_dialect * 3600.0 * 10
        acc = 0.0
        for idx, row in enumerate(stream_adi20()):
            raw_d = str(row.get("dialect") or row.get("label") or "")
            try:
                canon = canonicalize_dialect(raw_d).value
            except ValueError:
                continue
            dur = _extract_duration_sec(row)
            by_dialect[canon].append({
                "id": str(row.get("id", idx)),
                "dialect": canon,
                "speaker_id": str(row.get("speaker_id") or row.get("channel") or f"adi_{idx}"),
                "duration_sec": dur,
                "audio": row["audio"],
            })
            acc += dur
            if acc >= target_total_sec:
                break
        balanced = build_balanced_pool(
            by_dialect, hours_per_dialect=args.hours_per_dialect, seed=args.seed
        )
        splits = assign_speaker_disjoint_splits(balanced, seed=args.seed)
        DatasetDict({k: Dataset.from_list(v) for k, v in splits.items()}).save_to_disk(
            str(args.output_dir / "did_adi20")
        )

    elif args.task == "asr_specialists":
        fleurs_rows = _collect_stream(
            stream_fleurs_ar(split="train"),
            max_hours=args.hours_per_dialect,
            dialect_label="MSA",
            text_key="transcription",
        )
        sada_rows = _collect_stream(
            stream_sada22(split="train"),
            max_hours=args.hours_per_dialect,
            dialect_label="KSA",
            text_key="text",
        )
        masc_by_dialect: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for idx, row in enumerate(stream_masc(split="train")):
            raw_d = str(row.get("dialect") or "")
            try:
                canon = canonicalize_dialect(raw_d).value
            except ValueError:
                continue
            if canon not in {"EGY", "MOR"}:
                continue
            if sum(r["duration_sec"] for r in masc_by_dialect[canon]) >= args.hours_per_dialect * 3600.0:
                if all(
                    sum(r["duration_sec"] for r in masc_by_dialect[d]) >= args.hours_per_dialect * 3600.0
                    for d in ("EGY", "MOR")
                ):
                    break
                continue
            dur = _extract_duration_sec(row)
            masc_by_dialect[canon].append({
                "id": str(row.get("id", idx)),
                "dialect": canon,
                "speaker_id": str(row.get("speaker_id") or row.get("channel") or f"masc_{idx}"),
                "duration_sec": dur,
                "text": normalize_arabic(str(row.get("text", "")), mode=NormalizationMode.STRICT),
                "audio": row["audio"],
            })

        buckets = {
            "msa": cap_by_duration(fleurs_rows, max_hours=args.hours_per_dialect, seed=args.seed),
            "glf": cap_by_duration(sada_rows, max_hours=args.hours_per_dialect, seed=args.seed),
            "egy": cap_by_duration(masc_by_dialect["EGY"], max_hours=args.hours_per_dialect, seed=args.seed),
            "mor": cap_by_duration(masc_by_dialect["MOR"], max_hours=args.hours_per_dialect, seed=args.seed),
        }
        for name, rows in buckets.items():
            splits = assign_speaker_disjoint_splits(rows, seed=args.seed)
            DatasetDict({k: Dataset.from_list(v) for k, v in splits.items()}).save_to_disk(
                str(args.output_dir / f"asr_{name}")
            )

    elif args.task == "asr_pooled":
        # Pooled subset (~14h total balanced across 6 varieties at ~2.3h each by default).
        per_d = args.hours_per_dialect
        pool_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for idx, row in enumerate(stream_masc(split="train")):
            raw_d = str(row.get("dialect") or "")
            try:
                canon = canonicalize_dialect(raw_d).value
            except ValueError:
                continue
            dur = _extract_duration_sec(row)
            pool_map[canon].append({
                "id": str(row.get("id", idx)),
                "dialect": canon,
                "speaker_id": str(row.get("speaker_id") or row.get("channel") or f"pool_{idx}"),
                "duration_sec": dur,
                "text": normalize_arabic(str(row.get("text", "")), mode=NormalizationMode.STRICT),
                "audio": row["audio"],
            })
            if len(pool_map) >= 5 and all(
                sum(r["duration_sec"] for r in v) >= per_d * 3600.0 for v in pool_map.values()
            ):
                break
        pooled = build_balanced_pool(pool_map, hours_per_dialect=per_d, seed=args.seed)
        splits = assign_speaker_disjoint_splits(pooled, seed=args.seed)
        DatasetDict({k: Dataset.from_list(v) for k, v in splits.items()}).save_to_disk(
            str(args.output_dir / "asr_pooled")
        )

    elif args.task == "casablanca_eval":
        dialects = ["Algeria", "Egypt", "UAE", "Jordan", "Mauritania", "Morocco", "Palestine", "Yemen"]
        all_rows: list[dict[str, Any]] = []
        for cfg in dialects:
            rows = _collect_stream(
                stream_casablanca_benchmark(cfg, split="test"),
                max_hours=args.hours_per_dialect,
                dialect_label=cfg,
                text_key="transcription",
            )
            all_rows.extend(rows)
        Dataset.from_list(all_rows).save_to_disk(str(args.output_dir / "casablanca_test"))

    manifest = {"task": args.task, "hours_per_dialect": args.hours_per_dialect, "seed": args.seed}
    (args.output_dir / f"manifest_{args.task}.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
