"""Speaker-disjoint splitting, duration capping, and lazy HF streaming loaders."""

from __future__ import annotations

from collections import defaultdict
import random
from typing import Any, Iterable, Mapping


def assign_speaker_disjoint_splits(
    records: Iterable[Mapping[str, Any]],
    *,
    speaker_key: str = "speaker_id",
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Partition records into train/validation/test with zero speaker overlap."""
    if not (0.0 < train_ratio < 1.0 and 0.0 <= val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("Require 0 < train_ratio < 1, 0 <= val_ratio < 1, and train+val < 1")

    items = [dict(r) for r in records]
    if not items:
        return {"train": [], "validation": [], "test": []}

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, item in enumerate(items):
        spk = item.get(speaker_key)
        group_id = str(spk) if spk not in (None, "") else f"__anon_{idx}"
        groups[group_id].append(item)

    group_keys = sorted(groups.keys())
    random.Random(seed).shuffle(group_keys)

    total = len(items)
    train_target = round(total * train_ratio)
    val_target = round(total * val_ratio)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for key in group_keys:
        grp = groups[key]
        if len(splits["train"]) < train_target:
            splits["train"].extend(grp)
        elif len(splits["validation"]) < val_target:
            splits["validation"].extend(grp)
        else:
            splits["test"].extend(grp)

    return splits


def cap_by_duration(
    records: Iterable[Mapping[str, Any]],
    *,
    max_hours: float,
    duration_key: str = "duration_sec",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample records up to a max_hours audio budget."""
    if max_hours <= 0:
        raise ValueError("max_hours must be positive")
    items = [dict(r) for r in records]
    random.Random(seed).shuffle(items)

    max_sec = max_hours * 3600.0
    selected: list[dict[str, Any]] = []
    acc_sec = 0.0
    for item in items:
        dur = float(item.get(duration_key, 0.0))
        if dur <= 0:
            continue
        if acc_sec + dur > max_sec and selected:
            continue
        selected.append(item)
        acc_sec += dur
        if acc_sec >= max_sec:
            break
    return selected


def build_balanced_pool(
    records_by_dialect: Mapping[str, Iterable[Mapping[str, Any]]],
    *,
    hours_per_dialect: float,
    duration_key: str = "duration_sec",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build a balanced multi-dialect pool by capping each dialect equally."""
    pooled: list[dict[str, Any]] = []
    for offset, dialect in enumerate(sorted(records_by_dialect.keys())):
        capped = cap_by_duration(
            records_by_dialect[dialect],
            max_hours=hours_per_dialect,
            duration_key=duration_key,
            seed=seed + offset,
        )
        for row in capped:
            row.setdefault("dialect", dialect)
            pooled.append(row)
    random.Random(seed).shuffle(pooled)
    return pooled


def stream_adi20(max_hours: float = 20.0, *, split: str = "train") -> Any:
    """Lazily stream ArabicSpeech/ADI20 from HuggingFace (never downloads full 63 GB repo)."""
    from datasets import load_dataset

    return load_dataset("ArabicSpeech/ADI20", split=split, streaming=True)


def stream_masc(*, split: str = "train") -> Any:
    """Lazily stream MohamedRashad/MASC-Arabic in Parquet streaming mode."""
    from datasets import load_dataset

    return load_dataset("MohamedRashad/MASC-Arabic", split=split, streaming=True)


def stream_sada22(*, split: str = "train") -> Any:
    """Lazily stream MohamedRashad/SADA22 (Gulf/Saudi) in Parquet streaming mode."""
    from datasets import load_dataset

    return load_dataset("MohamedRashad/SADA22", split=split, streaming=True)


def stream_fleurs_ar(*, split: str = "train") -> Any:
    """Lazily stream google/fleurs ar_eg via Parquet conversion branch (datasets>=4.0 safe)."""
    from datasets import load_dataset

    url = f"hf://datasets/google/fleurs@refs/convert/parquet/ar_eg/{split}/*.parquet"
    return load_dataset("parquet", data_files={split: url}, split=split, streaming=True)


def stream_casablanca_benchmark(dialect: str, *, split: str = "test") -> Any:
    """Lazily stream UBC-NLP/Casablanca validation/test splits for zero-leakage eval."""
    from datasets import load_dataset

    if split not in {"validation", "test"}:
        raise ValueError("UBC-NLP/Casablanca only publishes 'validation' and 'test' splits")
    return load_dataset("UBC-NLP/Casablanca", dialect, split=split, streaming=True)
