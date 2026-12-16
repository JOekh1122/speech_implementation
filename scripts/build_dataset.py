"""CLI to stream compact Parquet subsets from open HuggingFace Arabic corpora.

Designed to run inside Cloud GPU environments (Colab/Kaggle) so full ~300 GB repos
are never downloaded to the local machine.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import io
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Iterable

import numpy as np
from scipy.signal import resample_poly

from voxarabica.data.splits import (
    ShardRowGroup,
    assign_speaker_disjoint_splits,
    collect_balanced_dialects,
    discover_hf_dialect_row_groups,
    discover_hf_dialect_shards,
    extract_audio_duration_sec,
    iter_hf_row_group_rows,
    merge_dialect_location_maps,
    select_confident_dialect_rows,
    stream_adi20,
    stream_casablanca_benchmark,
    stream_fleurs_ar,
    stream_masc,
    stream_parquet_shards,
    stream_sada22,
)
from voxarabica.did.models import LisanV2DialectIdentifier, classify_batch_lisan_v2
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


def _decode_waveform_16k(audio_entry: Any) -> np.ndarray | None:
    import soundfile as sf

    if not isinstance(audio_entry, dict):
        return None
    if audio_entry.get("bytes"):
        arr, sr = sf.read(io.BytesIO(audio_entry["bytes"]), dtype="float32", always_2d=False)
    elif audio_entry.get("array") is not None and audio_entry.get("sampling_rate"):
        arr = np.asarray(audio_entry["array"], dtype=np.float32)
        sr = int(audio_entry["sampling_rate"])
    else:
        return None

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float32)
    if sr != 16_000 and sr > 0:
        g = math.gcd(16_000, sr)
        arr = resample_poly(arr, 16_000 // g, sr // g).astype(np.float32)
    return arr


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


def _collect_masc_via_lisan_v2(
    *,
    specialist_hours: float,
    pooled_hours_per_dialect: float,
    min_confidence: float = 0.80,
    max_scan_rows: int = 80_000,
    batch_size: int = 32,
    seed: int = 42,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Stream dialectless MASC-Arabic and classify EGY/MOR/Pooled via Lisan v2 on GPU."""
    spec_targets = {DialectCode.EGY, DialectCode.MOR}
    pool_targets = {
        DialectCode.MSA,
        DialectCode.EGY,
        DialectCode.MOR,
        DialectCode.JOR,
        DialectCode.IRQ,
        DialectCode.KSA,
    }
    all_targets = spec_targets | pool_targets

    goal_sec = {d.value: pooled_hours_per_dialect * 3600.0 for d in pool_targets}
    for d in spec_targets:
        goal_sec[d.value] = specialist_hours * 3600.0

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    acc_sec: dict[str, float] = defaultdict(float)

    print("Loading Lisan v2 to auto-tag dialectless MASC-Arabic stream...", flush=True)
    lisan = LisanV2DialectIdentifier()
    pending_rows: list[dict[str, Any]] = []
    pending_waves: list[np.ndarray] = []
    scanned = 0

    def _flush_batch() -> None:
        if not pending_rows:
            return
        preds = classify_batch_lisan_v2(pending_waves, did_model=lisan, batch_size=batch_size)
        filtered = select_confident_dialect_rows(
            pending_rows,
            preds,
            min_confidence=min_confidence,
            hours_per_dialect=specialist_hours,
            target_dialects=all_targets,
        )
        for code, new_rows in filtered.items():
            cap = goal_sec.get(code, 0.0)
            for row in new_rows:
                if acc_sec[code] >= cap:
                    break
                buckets[code].append(row)
                acc_sec[code] += float(row["duration_sec"])
        pending_rows.clear()
        pending_waves.clear()

    t0 = time.perf_counter()
    for idx, row in enumerate(stream_masc(shuffle=True, seed=seed)):
        if idx >= max_scan_rows:
            break
        scanned += 1
        dur = extract_audio_duration_sec(row)
        if not (1.5 <= dur <= 28.0):
            continue
        raw_text = str(row.get("text") or "")
        norm_text = normalize_arabic(raw_text, mode=NormalizationMode.STRICT)
        if not norm_text:
            continue
        wave = _decode_waveform_16k(row.get("audio"))
        if wave is None or len(wave) == 0:
            continue

        pending_rows.append({
            "id": str(row.get("video_id") or row.get("id") or f"masc_{idx}"),
            "speaker_id": str(row.get("video_id") or f"masc_spk_{idx}"),
            "duration_sec": dur,
            "text": norm_text,
            "audio": row["audio"],
        })
        pending_waves.append(wave)

        if len(pending_rows) >= batch_size:
            _flush_batch()
            if scanned % 1000 < batch_size:
                hrs_str = ", ".join(f"{k}:{acc_sec[k]/3600:.2f}h" for k in sorted(acc_sec.keys()))
                print(
                    f"  MASC scanned={scanned} ({time.perf_counter()-t0:.0f}s) -> {hrs_str}",
                    flush=True,
                )
            if all(acc_sec[k] >= v for k, v in goal_sec.items()):
                break

    _flush_batch()

    # Supplement MOR with Casablanca validation split (NOT test!) if MASC yields < 4.0h
    if acc_sec["MOR"] < min(4.0 * 3600.0, specialist_hours * 3600.0):
        needed_h = max(0.5, specialist_hours - acc_sec["MOR"] / 3600.0)
        print(
            f"Supplementing MOR ({acc_sec['MOR']/3600:.2f}h from MASC) with "
            f"UBC-NLP/Casablanca validation split (up to {needed_h:.2f}h)...",
            flush=True,
        )
        cb_val = collect_balanced_dialects(
            (dict(r, dialect="MOR") for r in stream_casablanca_benchmark("Morocco", split="validation")),
            hours_per_dialect=needed_h,
            target_dialects=[DialectCode.MOR],
            require_multi_dialect=False,
            max_scan_rows=20_000,
            require_text=True,
            text_keys=("transcription", "text"),
        )
        buckets["MOR"].extend(_normalize_rows_strict(cb_val.get("MOR", [])))

    pooled_rows: list[dict[str, Any]] = []
    pool_cap_sec = pooled_hours_per_dialect * 3600.0
    for d in sorted(t.value for t in pool_targets):
        d_acc = 0.0
        for row in buckets.get(d, []):
            if d_acc >= pool_cap_sec:
                break
            pooled_rows.append(row)
            d_acc += float(row["duration_sec"])
    random.Random(seed).shuffle(pooled_rows)
    return dict(buckets), pooled_rows


def _build_fleurs_msa(hours: float, max_scan_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split_name in ("train", "validation"):
        rem_h = hours - sum(float(r["duration_sec"]) for r in rows) / 3600.0
        if rem_h <= 0.05:
            break
        res = collect_balanced_dialects(
            (dict(r, dialect="MSA") for r in stream_fleurs_ar(split=split_name)),
            hours_per_dialect=rem_h,
            target_dialects=[DialectCode.MSA],
            require_multi_dialect=False,
            max_scan_rows=max_scan_rows,
            require_text=True,
            text_keys=("transcription", "text"),
        )
        rows.extend(_normalize_rows_strict(res.get("MSA", [])))
    return rows


def _build_sada_glf(hours: float, max_scan_rows: int, seed: int) -> list[dict[str, Any]]:
    res = collect_balanced_dialects(
        (dict(r, dialect="KSA") for r in stream_sada22(shuffle=True, seed=seed)),
        hours_per_dialect=hours,
        target_dialects=[DialectCode.KSA],
        require_multi_dialect=False,
        max_scan_rows=max_scan_rows,
        require_text=True,
        text_keys=("text", "cleaned_text", "transcription"),
    )
    return _normalize_rows_strict(res.get("KSA", []))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compact streamed VoxArabica++ subsets.")
    parser.add_argument(
        "--task",
        choices=["did", "asr_all", "asr_specialists", "asr_pooled", "casablanca_eval"],
        required=True,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hours-per-dialect", type=float, default=0.75)
    parser.add_argument("--pooled-hours-per-dialect", type=float, default=2.3)
    parser.add_argument("--min-did-confidence", type=float, default=0.80)
    parser.add_argument("--max-scan-rows", type=int, default=80_000)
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

    elif args.task in {"asr_all", "asr_specialists", "asr_pooled"}:
        if args.task in {"asr_all", "asr_specialists"}:
            print("Streaming google/fleurs (MSA) & MohamedRashad/SADA22 (GLF)...", flush=True)
            msa_rows = _build_fleurs_msa(args.hours_per_dialect, args.max_scan_rows)
            glf_rows = _build_sada_glf(args.hours_per_dialect, args.max_scan_rows, args.seed)
            for name, rows in (("msa", msa_rows), ("glf", glf_rows)):
                splits = assign_speaker_disjoint_splits(rows, seed=args.seed)
                _save_dataset_dict(splits, args.output_dir / f"asr_{name}")
                _print_split_summary(f"asr_{name}", splits)

        masc_spec_h = args.hours_per_dialect if args.task in {"asr_all", "asr_specialists"} else 2.5
        masc_buckets, pooled_rows = _collect_masc_via_lisan_v2(
            specialist_hours=masc_spec_h,
            pooled_hours_per_dialect=args.pooled_hours_per_dialect,
            min_confidence=args.min_did_confidence,
            max_scan_rows=args.max_scan_rows,
            seed=args.seed,
        )

        if args.task in {"asr_all", "asr_specialists"}:
            for name, code in (("egy", "EGY"), ("mor", "MOR")):
                splits = assign_speaker_disjoint_splits(masc_buckets.get(code, []), seed=args.seed)
                _save_dataset_dict(splits, args.output_dir / f"asr_{name}")
                _print_split_summary(f"asr_{name}", splits)

        if args.task in {"asr_all", "asr_pooled"}:
            # Ensure MSA and GLF are also well represented in the balanced pooled set
            if args.task == "asr_pooled":
                msa_rows = _build_fleurs_msa(args.pooled_hours_per_dialect, args.max_scan_rows)
                glf_rows = _build_sada_glf(args.pooled_hours_per_dialect, args.max_scan_rows, args.seed)
            pool_cap_sec = args.pooled_hours_per_dialect * 3600.0
            for extra_rows in (msa_rows, glf_rows):
                acc = 0.0
                for r in extra_rows:
                    if acc >= pool_cap_sec:
                        break
                    pooled_rows.append(r)
                    acc += float(r["duration_sec"])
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
