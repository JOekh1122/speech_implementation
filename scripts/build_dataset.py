"""CLI to stream compact Parquet subsets from open HuggingFace Arabic corpora.

Designed to run inside Cloud GPU environments (Colab/Kaggle) so full ~300 GB repos
are never downloaded to the local machine.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time
from typing import Any, Iterable

from voxarabica.data.splits import (
    ShardRowGroup,
    assign_speaker_disjoint_splits,
    collect_balanced_dialects,
    discover_hf_dialect_row_groups,
    discover_hf_dialect_shards,
    iter_hf_row_group_rows,
    merge_dialect_location_maps,
    stream_adi20,
    stream_casablanca_benchmark,
    stream_fleurs_ar,
    stream_masc,
    stream_parquet_shards,
    stream_sada22,
)
from voxarabica.preprocessing.normalize import NormalizationMode, normalize_arabic
from voxarabica.router import DialectCode


def _save_dataset_dict(splits: dict[str, list[dict[str, Any]]], out_path: Path) -> None:
    from datasets import Audio, Dataset, DatasetDict

    ds_dict = DatasetDict({
        split_name: Dataset.from_list(rows).cast_column("audio", Audio(sampling_rate=16_000))
        for split_name, rows in splits.items()
        if rows
    })
    ds_dict.save_to_disk(str(out_path))


def _print_split_summary(label: str, splits: dict[str, list[dict[str, Any]]]) -> None:
    print(f"\n=== Saved {label} ===", flush=True)
    for split_name, rows in splits.items():
        hours = sum(float(r.get("duration_sec", 0.0)) for r in rows) / 3600.0
        counts = dict(sorted(Counter(r["dialect"] for r in rows).items()))
        print(f"  {split_name}: {len(rows)} rows ({hours:.2f}h) -> {counts}", flush=True)


def _normalize_rows_strict(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for r in rows:
        norm = normalize_arabic(str(r.get("text", "")), mode=NormalizationMode.STRICT)
        if norm:
            cleaned.append({**r, "text": norm})
    return cleaned


def _collect_from_row_group_map(
    loc_map: dict[str, list[ShardRowGroup]],
    *,
    hours_per_dialect: float,
    max_adjacent_groups: int = 4,
    require_text: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    ordered_dialects = [d for d in sorted(loc_map.keys()) if loc_map[d]]
    for idx, dialect_code in enumerate(ordered_dialects, start=1):
        t0 = time.perf_counter()
        d_enum = DialectCode(dialect_code)
        locs = loc_map[dialect_code]
        rg_stream = iter_hf_row_group_rows(locs, max_adjacent_groups=max_adjacent_groups)
        res = collect_balanced_dialects(
            rg_stream,
            hours_per_dialect=hours_per_dialect,
            target_dialects=[d_enum],
            require_multi_dialect=False,
            max_scan_rows=20_000,
            require_text=require_text,
        )
        rows = res.get(dialect_code, [])
        buckets[dialect_code] = rows
        hrs = sum(float(r.get("duration_sec", 0.0)) for r in rows) / 3600.0
        dt = time.perf_counter() - t0
        rg_tag = locs[0].row_group
        print(
            f"  [{idx}/{len(ordered_dialects)}] {dialect_code}: {len(rows)} rows ({hrs:.2f}h) "
            f"in {dt:.1f}s (rg={rg_tag})",
            flush=True,
        )
    return buckets


def _collect_from_shard_map(
    shard_map: dict[str, list[str]],
    *,
    hours_per_dialect: float,
    require_text: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    ordered_dialects = [d for d in sorted(shard_map.keys()) if shard_map[d]]
    for idx, dialect_code in enumerate(ordered_dialects, start=1):
        t0 = time.perf_counter()
        d_enum = DialectCode(dialect_code)
        shard_stream = stream_parquet_shards(shard_map[dialect_code], decode_audio=False)
        res = collect_balanced_dialects(
            shard_stream,
            hours_per_dialect=hours_per_dialect,
            target_dialects=[d_enum],
            require_multi_dialect=False,
            max_scan_rows=20_000,
            require_text=require_text,
        )
        rows = res.get(dialect_code, [])
        buckets[dialect_code] = rows
        hrs = sum(float(r.get("duration_sec", 0.0)) for r in rows) / 3600.0
        dt = time.perf_counter() - t0
        print(
            f"  [{idx}/{len(ordered_dialects)}] {dialect_code}: {len(rows)} rows ({hrs:.2f}h) in {dt:.1f}s",
            flush=True,
        )
    return buckets


def _collect_per_dialect_from_shards(
    repo_id: str,
    *,
    target_dialects: Iterable[DialectCode],
    hours_per_dialect: float,
    shards_per_dialect: int = 1,
    max_probes: int = 45,
    require_text: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    targets = list(target_dialects)
    print(f"Probing {repo_id} Parquet metadata for {len(targets)} dialects...", flush=True)
    shard_map = discover_hf_dialect_shards(
        repo_id,
        split_keyword="train",
        target_dialects=targets,
        shards_per_dialect=shards_per_dialect,
        max_probes=max_probes,
    )
    print(
        f"Discovered {len(shard_map)} dialects across probed {repo_id} shards: "
        f"{sorted(shard_map.keys())}",
        flush=True,
    )
    if len(shard_map) < 2:
        return {}
    return _collect_from_shard_map(
        shard_map, hours_per_dialect=hours_per_dialect, require_text=require_text
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compact streamed VoxArabica++ subsets.")
    parser.add_argument(
        "--task",
        choices=["did", "asr_specialists", "asr_pooled", "casablanca_eval"],
        required=True,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hours-per-dialect", type=float, default=0.75)
    parser.add_argument("--max-scan-rows", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "did":
        all_targets = list(DialectCode)
        print("Probing ArabicSpeech/ADI17 (all 40 train shards) + ArabicSpeech/ADI20...", flush=True)
        adi17_map = discover_hf_dialect_row_groups(
            "ArabicSpeech/ADI17",
            split_keyword="train",
            target_dialects=all_targets,
            locations_per_dialect=1,
            max_probes=40,
        )
        missing_targets = [d for d in all_targets if d.value not in adi17_map]
        adi20_map = discover_hf_dialect_row_groups(
            "ArabicSpeech/ADI20",
            split_keyword="train",
            target_dialects=missing_targets or all_targets,
            locations_per_dialect=1,
            max_probes=45,
        )
        combined_map = merge_dialect_location_maps(adi17_map, adi20_map, locations_per_dialect=1)
        print(
            f"Combined ADI17+ADI20 coverage ({len(combined_map)} dialects): "
            f"{sorted(combined_map.keys())}",
            flush=True,
        )
        buckets = (
            _collect_from_row_group_map(
                combined_map,
                hours_per_dialect=args.hours_per_dialect,
                max_adjacent_groups=4,
                require_text=False,
            )
            if len(combined_map) >= 2
            else {}
        )
        if len(buckets) < 2:
            print("Metadata probe found <2 dialects; falling back to shuffled streaming...", flush=True)
            buckets = collect_balanced_dialects(
                stream_adi20(shuffle=True, seed=args.seed),
                hours_per_dialect=args.hours_per_dialect,
                target_dialects=all_targets,
                require_multi_dialect=True,
                max_scan_rows=args.max_scan_rows,
                require_text=False,
                progress_every=500,
            )
        all_rows = [row for rows in buckets.values() for row in rows]
        random.Random(args.seed).shuffle(all_rows)
        splits = assign_speaker_disjoint_splits(all_rows, seed=args.seed)
        _save_dataset_dict(splits, args.output_dir / "did_adi20")
        _print_split_summary("did_adi20", splits)

    elif args.task == "asr_specialists":
        fleurs_buckets = collect_balanced_dialects(
            (dict(r, dialect="MSA") for r in stream_fleurs_ar(split="train")),
            hours_per_dialect=args.hours_per_dialect,
            target_dialects=[DialectCode.MSA],
            require_multi_dialect=False,
            max_scan_rows=args.max_scan_rows,
            require_text=True,
            text_keys=("transcription", "text"),
        )
        sada_buckets = collect_balanced_dialects(
            (dict(r, dialect="KSA") for r in stream_sada22(shuffle=True, seed=args.seed)),
            hours_per_dialect=args.hours_per_dialect,
            target_dialects=[DialectCode.KSA],
            require_multi_dialect=False,
            max_scan_rows=args.max_scan_rows,
            require_text=True,
        )
        masc_buckets = _collect_per_dialect_from_shards(
            "MohamedRashad/MASC-Arabic",
            target_dialects=[DialectCode.EGY, DialectCode.MOR],
            hours_per_dialect=args.hours_per_dialect,
            shards_per_dialect=3,
            max_probes=120,
            require_text=True,
        )
        if len(masc_buckets) < 2:
            masc_buckets = collect_balanced_dialects(
                stream_masc(shuffle=True, seed=args.seed),
                hours_per_dialect=args.hours_per_dialect,
                target_dialects=[DialectCode.EGY, DialectCode.MOR],
                require_multi_dialect=True,
                max_scan_rows=args.max_scan_rows,
                require_text=True,
                progress_every=500,
            )

        specialist_rows = {
            "msa": _normalize_rows_strict(fleurs_buckets.get("MSA", [])),
            "glf": _normalize_rows_strict(sada_buckets.get("KSA", [])),
            "egy": _normalize_rows_strict(masc_buckets.get("EGY", [])),
            "mor": _normalize_rows_strict(masc_buckets.get("MOR", [])),
        }
        for name, rows in specialist_rows.items():
            splits = assign_speaker_disjoint_splits(rows, seed=args.seed)
            _save_dataset_dict(splits, args.output_dir / f"asr_{name}")
            _print_split_summary(f"asr_{name}", splits)

    elif args.task == "asr_pooled":
        pool_targets = [
            DialectCode.MSA,
            DialectCode.EGY,
            DialectCode.MOR,
            DialectCode.JOR,
            DialectCode.IRQ,
            DialectCode.KSA,
        ]
        buckets = _collect_per_dialect_from_shards(
            "MohamedRashad/MASC-Arabic",
            target_dialects=pool_targets,
            hours_per_dialect=args.hours_per_dialect,
            shards_per_dialect=2,
            max_probes=120,
            require_text=True,
        )
        if len(buckets) < 2:
            buckets = collect_balanced_dialects(
                stream_masc(shuffle=True, seed=args.seed),
                hours_per_dialect=args.hours_per_dialect,
                target_dialects=pool_targets,
                require_multi_dialect=True,
                max_scan_rows=args.max_scan_rows,
                require_text=True,
                progress_every=500,
            )
        pooled_rows = _normalize_rows_strict([r for rows in buckets.values() for r in rows])
        random.Random(args.seed).shuffle(pooled_rows)
        splits = assign_speaker_disjoint_splits(pooled_rows, seed=args.seed)
        _save_dataset_dict(splits, args.output_dir / "asr_pooled")
        _print_split_summary("asr_pooled", splits)

    elif args.task == "casablanca_eval":
        from datasets import Audio, Dataset

        dialects = [
            "Algeria",
            "Egypt",
            "UAE",
            "Jordan",
            "Mauritania",
            "Morocco",
            "Palestine",
            "Yemen",
        ]
        all_rows: list[dict[str, Any]] = []
        for cfg in dialects:
            cfg_buckets = collect_balanced_dialects(
                (dict(r, dialect=cfg) for r in stream_casablanca_benchmark(cfg, split="test")),
                hours_per_dialect=args.hours_per_dialect,
                require_multi_dialect=False,
                max_scan_rows=args.max_scan_rows,
                require_text=True,
                text_keys=("transcription", "text"),
            )
            for rows in cfg_buckets.values():
                all_rows.extend(_normalize_rows_strict(rows))

        Dataset.from_list(all_rows).cast_column("audio", Audio(sampling_rate=16_000)).save_to_disk(
            str(args.output_dir / "casablanca_test")
        )
        print(f"\n=== Saved casablanca_test: {len(all_rows)} rows ===", flush=True)

    manifest = {
        "task": args.task,
        "hours_per_dialect": args.hours_per_dialect,
        "seed": args.seed,
    }
    (args.output_dir / f"manifest_{args.task}.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
