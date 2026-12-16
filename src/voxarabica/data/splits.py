"""Speaker-disjoint splitting, duration capping, and lazy HF streaming loaders."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import io
import random
import time
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence, TypeVar

from voxarabica.router import DialectCode, DialectScore, canonicalize_dialect

T = TypeVar("T")


@dataclass(frozen=True)
class ShardRowGroup:
    """Exact Parquet shard path + row-group index containing a target dialect."""

    path: str
    row_group: int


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


def assemble_balanced_asr_pool(
    dialect_buckets: Mapping[str, Iterable[Mapping[str, Any]]],
    *,
    hours_per_dialect: float,
    duration_key: str = "duration_sec",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build a balanced ASR pooled dataset ensuring each dialect appears once up to budget."""
    normalized_buckets: dict[str, list[dict[str, Any]]] = {}
    for dialect, rows in dialect_buckets.items():
        canon = canonicalize_dialect(dialect).value
        bucket_rows: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["dialect"] = canon
            bucket_rows.append(item)
        if bucket_rows:
            normalized_buckets.setdefault(canon, []).extend(bucket_rows)
    return build_balanced_pool(
        normalized_buckets,
        hours_per_dialect=hours_per_dialect,
        duration_key=duration_key,
        seed=seed,
    )


def stratified_sample_indices(
    labels: Sequence[str],
    max_items: int,
    *,
    seed: int = 42,
) -> list[int]:
    """Select up to max_items indices balanced across strata via round-robin sampling."""
    n = len(labels)
    if max_items <= 0 or max_items >= n:
        indices = list(range(n))
        random.Random(seed).shuffle(indices)
        return indices

    rng = random.Random(seed)
    by_label: dict[str, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        by_label[str(label)].append(idx)

    queues = []
    for label in sorted(by_label.keys()):
        idxs = by_label[label]
        rng.shuffle(idxs)
        queues.append(idxs)

    chosen: list[int] = []
    while len(chosen) < max_items and any(queues):
        for q in queues:
            if q and len(chosen) < max_items:
                chosen.append(q.pop())
    return chosen


def stratified_subsample(
    records: Iterable[Mapping[str, Any]],
    max_items: int,
    *,
    key: str = "dialect",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Return a stratified subsample of up to max_items records balanced across strata."""
    items = [dict(r) for r in records]
    indices = stratified_sample_indices(
        [str(item.get(key, "")) for item in items],
        max_items,
        seed=seed,
    )
    return [items[i] for i in indices]


def extract_audio_duration_sec(row: Mapping[str, Any], default_sec: float = 5.0) -> float:
    """Measure utterance duration without decoding full arrays when compressed bytes exist."""
    if "duration" in row and row["duration"] is not None:
        return float(row["duration"])
    if "duration_sec" in row and row["duration_sec"] is not None:
        return float(row["duration_sec"])
    audio = row.get("audio")
    if isinstance(audio, Mapping):
        raw_bytes = audio.get("bytes")
        if raw_bytes:
            try:
                import soundfile as sf

                info = sf.info(io.BytesIO(raw_bytes))
                if info.frames > 0 and info.samplerate > 0:
                    return float(info.frames) / float(info.samplerate)
            except Exception:
                pass
        arr = audio.get("array")
        sr = audio.get("sampling_rate")
        if arr is not None and sr:
            return float(len(arr)) / float(sr)
    return default_sec


def strided_probe_order(items: Sequence[T], *, stride_buckets: int = 25) -> list[T]:
    """Reorder items by striding evenly across buckets so sorted shards are sampled uniformly."""
    n = len(items)
    if n <= 1:
        return list(items)
    step = max(1, n // max(1, stride_buckets))
    ordered: list[T] = []
    seen: set[int] = set()
    for offset in range(step):
        for idx in range(offset, n, step):
            if idx not in seen:
                seen.add(idx)
                ordered.append(items[idx])
    return ordered


def select_dialect_shards(
    shard_paths: Sequence[str],
    probe_dialects_fn: Callable[[str], set[str]],
    *,
    target_dialects: Iterable[DialectCode] | None = None,
    shards_per_dialect: int = 2,
    max_probes: int = 90,
    stride_buckets: int = 25,
) -> dict[str, list[str]]:
    """Probe strided shards and collect up to shards_per_dialect paths per canonical dialect."""
    target_set = {d.value for d in target_dialects} if target_dialects is not None else None
    selected: dict[str, list[str]] = defaultdict(list)

    for shard_path in strided_probe_order(shard_paths, stride_buckets=stride_buckets)[:max_probes]:
        found = probe_dialects_fn(shard_path)
        for raw_label in found:
            try:
                canon = canonicalize_dialect(raw_label).value
            except ValueError:
                continue
            if target_set is not None and canon not in target_set:
                continue
            if len(selected[canon]) < shards_per_dialect and shard_path not in selected[canon]:
                selected[canon].append(shard_path)

        if target_set is not None and all(
            len(selected.get(d, ())) >= shards_per_dialect for d in target_set
        ):
            break

    return {dialect: paths for dialect, paths in selected.items() if paths}


def merge_dialect_shard_maps(
    *maps: Mapping[str, Sequence[str]],
    shards_per_dialect: int = 1,
) -> dict[str, list[str]]:
    """Merge per-dialect shard maps from multiple corpora (e.g. ADI17 + ADI20)."""
    merged: dict[str, list[str]] = defaultdict(list)
    for mapping in maps:
        for dialect, paths in mapping.items():
            for path in paths:
                if len(merged[dialect]) >= shards_per_dialect:
                    break
                if path not in merged[dialect]:
                    merged[dialect].append(path)
    return {dialect: paths for dialect, paths in merged.items() if paths}


def adjacent_row_group_order(
    start_rg: int,
    num_row_groups: int,
    *,
    max_groups: int = 4,
) -> list[int]:
    """Return row-group indices radiating outward from start_rg within [0, num_row_groups)."""
    if num_row_groups <= 0 or max_groups <= 0:
        return []
    clamped_start = min(max(0, start_rg), num_row_groups - 1)
    order = [clamped_start]
    step = 1
    while len(order) < min(max_groups, num_row_groups):
        added = False
        if clamped_start + step < num_row_groups:
            order.append(clamped_start + step)
            added = True
        if len(order) < min(max_groups, num_row_groups) and clamped_start - step >= 0:
            order.append(clamped_start - step)
            added = True
        if not added:
            break
        step += 1
    return order


def select_dialect_row_groups(
    shard_paths: Sequence[str],
    probe_rg_fn: Callable[[str], Mapping[int, set[str]]],
    *,
    target_dialects: Iterable[DialectCode] | None = None,
    locations_per_dialect: int = 1,
    max_probes: int = 45,
    stride_buckets: int = 25,
) -> dict[str, list[ShardRowGroup]]:
    """Probe strided shards and record exact (path, row_group) locations per dialect."""
    target_set = {d.value for d in target_dialects} if target_dialects is not None else None
    selected: dict[str, list[ShardRowGroup]] = defaultdict(list)

    for shard_path in strided_probe_order(shard_paths, stride_buckets=stride_buckets)[:max_probes]:
        rg_map = probe_rg_fn(shard_path)
        for rg_idx in sorted(rg_map.keys()):
            for raw_label in rg_map[rg_idx]:
                try:
                    canon = canonicalize_dialect(raw_label).value
                except ValueError:
                    continue
                if target_set is not None and canon not in target_set:
                    continue
                loc = ShardRowGroup(path=shard_path, row_group=rg_idx)
                existing = selected.get(canon, ())
                if len(existing) < locations_per_dialect and loc not in existing:
                    selected[canon].append(loc)

        if target_set is not None and all(
            len(selected.get(d, ())) >= locations_per_dialect for d in target_set
        ):
            break

    return {dialect: locs for dialect, locs in selected.items() if locs}


def merge_dialect_location_maps(
    *maps: Mapping[str, Sequence[ShardRowGroup]],
    locations_per_dialect: int = 1,
) -> dict[str, list[ShardRowGroup]]:
    """Merge per-dialect ShardRowGroup maps across multiple corpora (e.g. ADI17 + ADI20)."""
    merged: dict[str, list[ShardRowGroup]] = defaultdict(list)
    for mapping in maps:
        for dialect, locs in mapping.items():
            for loc in locs:
                if len(merged.get(dialect, ())) >= locations_per_dialect:
                    break
                if loc not in merged.get(dialect, ()):
                    merged[dialect].append(loc)
    return {dialect: locs for dialect, locs in merged.items() if locs}


def discover_hf_dialect_row_groups(
    repo_id: str,
    *,
    split_keyword: str = "train",
    target_dialects: Iterable[DialectCode] | None = None,
    locations_per_dialect: int = 1,
    max_probes: int = 45,
) -> dict[str, list[ShardRowGroup]]:
    """Probe Parquet metadata and row groups to pinpoint exact dialect locations."""
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    fs = HfFileSystem()
    all_parquets = sorted(fs.glob(f"datasets/{repo_id}/**/*.parquet"))
    if split_keyword:
        filtered = [p for p in all_parquets if f"/{split_keyword}" in p or f"{split_keyword}-" in p]
        if filtered:
            all_parquets = filtered
    if all_parquets:
        print(
            f"Found {len(all_parquets)} Parquet shards for {repo_id} "
            f"(sample: {all_parquets[0]})",
            flush=True,
        )

    warned_error = False
    check_multi_rg = len(all_parquets) <= 50

    def _probe(path: str) -> dict[int, set[str]]:
        nonlocal warned_error
        for attempt, delay in enumerate((0.15, 2.0, 5.0)):
            time.sleep(delay)
            try:
                with fs.open(path, "rb") as fh:
                    pf = pq.ParquetFile(fh)
                    cols = set(pf.schema_arrow.names)
                    col = "dialect" if "dialect" in cols else ("label" if "label" in cols else None)
                    if col is None:
                        return {}
                    rg_indices = [0]
                    if check_multi_rg and pf.num_row_groups > 1:
                        rg_indices.extend([pf.num_row_groups // 2, pf.num_row_groups - 1])
                    out: dict[int, set[str]] = {}
                    for rg in sorted(set(rg_indices)):
                        table = pf.read_row_group(rg, columns=[col])
                        vals = {str(v) for v in table.column(col).to_pylist() if v is not None}
                        if vals:
                            out[rg] = vals
                    return out
            except Exception as exc:
                if attempt == 2 and not warned_error:
                    print(f"Warning: Parquet probe failed for {path}: {exc}", flush=True)
                    warned_error = True
        return {}

    selected = select_dialect_row_groups(
        all_parquets,
        _probe,
        target_dialects=target_dialects,
        locations_per_dialect=locations_per_dialect,
        max_probes=max_probes,
    )
    return {
        dialect: [ShardRowGroup(path=f"hf://{loc.path}", row_group=loc.row_group) for loc in locs]
        for dialect, locs in selected.items()
    }


def iter_hf_row_group_rows(
    locations: Sequence[ShardRowGroup],
    *,
    max_adjacent_groups: int = 4,
) -> Iterator[dict[str, Any]]:
    """Yield rows directly from target Parquet row groups without reading earlier groups."""
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    fs = HfFileSystem()
    for loc in locations:
        fs_path = loc.path.removeprefix("hf://")
        with fs.open(fs_path, "rb") as fh:
            pf = pq.ParquetFile(fh)
            for rg in adjacent_row_group_order(
                loc.row_group, pf.num_row_groups, max_groups=max_adjacent_groups
            ):
                table = pf.read_row_group(rg)
                for row in table.to_pylist():
                    yield row


def discover_hf_dialect_shards(
    repo_id: str,
    *,
    split_keyword: str = "train",
    target_dialects: Iterable[DialectCode] | None = None,
    shards_per_dialect: int = 1,
    max_probes: int = 45,
) -> dict[str, list[str]]:
    """Read only the Parquet dialect column via HfFileSystem to locate per-dialect shards."""
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    fs = HfFileSystem()
    all_parquets = sorted(fs.glob(f"datasets/{repo_id}/**/*.parquet"))
    if split_keyword:
        filtered = [p for p in all_parquets if f"/{split_keyword}" in p or f"{split_keyword}-" in p]
        if filtered:
            all_parquets = filtered
    if all_parquets:
        print(
            f"Found {len(all_parquets)} Parquet shards for {repo_id} "
            f"(sample: {all_parquets[0]})",
            flush=True,
        )

    warned_error = False
    check_multi_rg = len(all_parquets) <= 50

    def _probe(path: str) -> set[str]:
        nonlocal warned_error
        for attempt, delay in enumerate((0.15, 2.0, 5.0)):
            time.sleep(delay)
            try:
                with fs.open(path, "rb") as fh:
                    pf = pq.ParquetFile(fh)
                    cols = set(pf.schema_arrow.names)
                    col = "dialect" if "dialect" in cols else ("label" if "label" in cols else None)
                    if col is None:
                        return set()
                    rg_indices = [0]
                    if check_multi_rg and pf.num_row_groups > 1:
                        rg_indices.extend({pf.num_row_groups // 2, pf.num_row_groups - 1})
                    found: set[str] = set()
                    for rg in sorted(set(rg_indices)):
                        table = pf.read_row_group(rg, columns=[col])
                        for val in table.column(col).to_pylist():
                            if val is not None:
                                found.add(str(val))
                    return found
            except Exception as exc:
                if attempt == 2 and not warned_error:
                    print(f"Warning: Parquet probe failed for {path}: {exc}", flush=True)
                    warned_error = True
        return set()

    selected = select_dialect_shards(
        all_parquets,
        _probe,
        target_dialects=target_dialects,
        shards_per_dialect=shards_per_dialect,
        max_probes=max_probes,
    )
    return {dialect: [f"hf://{p}" for p in paths] for dialect, paths in selected.items()}


def stream_parquet_shards(shard_urls: Sequence[str], *, decode_audio: bool = False) -> Any:
    """Lazily stream only the given Parquet shard URLs."""
    from datasets import Audio, load_dataset

    ds = load_dataset("parquet", data_files=list(shard_urls), split="train", streaming=True)
    if not decode_audio and "audio" in getattr(ds, "column_names", []):
        ds = ds.cast_column("audio", Audio(decode=False))
    return ds


def collect_balanced_dialects(
    rows_iter: Iterable[Mapping[str, Any]],
    *,
    hours_per_dialect: float,
    target_dialects: Iterable[DialectCode] | None = None,
    require_multi_dialect: bool = True,
    max_scan_rows: int = 200_000,
    require_text: bool = False,
    text_keys: tuple[str, ...] = ("text", "transcription"),
    progress_every: int = 0,
) -> dict[str, list[dict[str, Any]]]:
    """Stream rows and accumulate up to hours_per_dialect for each canonical dialect."""
    if hours_per_dialect <= 0:
        raise ValueError("hours_per_dialect must be positive")

    target_set = {d.value for d in target_dialects} if target_dialects is not None else None
    target_sec = hours_per_dialect * 3600.0
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    acc_sec: dict[str, float] = defaultdict(float)
    kept_total = 0

    for idx, row in enumerate(rows_iter):
        if idx >= max_scan_rows:
            break
        raw_d = str(row.get("dialect") or row.get("label") or "")
        try:
            canon = canonicalize_dialect(raw_d).value
        except ValueError:
            continue

        if target_set is not None and canon not in target_set:
            continue
        if acc_sec[canon] >= target_sec:
            if target_set is not None and all(acc_sec[d] >= target_sec for d in target_set):
                break
            continue

        text = ""
        for k in text_keys:
            if row.get(k):
                text = str(row[k])
                break
        if require_text and not text.strip():
            continue

        dur = extract_audio_duration_sec(row)
        item: dict[str, Any] = {
            "id": str(row.get("id", idx)),
            "dialect": canon,
            "speaker_id": str(row.get("speaker_id") or row.get("channel") or f"spk_{idx}"),
            "duration_sec": dur,
            "audio": row["audio"],
        }
        if text:
            item["text"] = text
        buckets[canon].append(item)
        acc_sec[canon] += dur
        kept_total += 1

        if progress_every > 0 and kept_total % progress_every == 0:
            filled = sum(1 for v in acc_sec.values() if v >= target_sec)
            print(
                f"Collected {kept_total} kept rows across {len(buckets)} dialects "
                f"({filled} at target cap)...",
                flush=True,
            )

        if target_set is not None and all(acc_sec[d] >= target_sec for d in target_set):
            break

    if require_multi_dialect and len(buckets) < 2:
        raise RuntimeError(
            f"Expected multi-dialect stream, but only collected {list(buckets.keys())}. "
            "Check shard shuffling or max_scan_rows."
        )
    return dict(buckets)


def _apply_stream_prep(ds: Any, *, shuffle: bool, seed: int, buffer_size: int) -> Any:
    from datasets import Audio

    if "audio" in getattr(ds, "column_names", []):
        ds = ds.cast_column("audio", Audio(decode=False))
    if shuffle:
        ds = ds.shuffle(seed=seed, buffer_size=buffer_size)
    return ds


def stream_adi20(
    *, split: str = "train", shuffle: bool = True, seed: int = 42, buffer_size: int = 64
) -> Any:
    """Lazily stream ArabicSpeech/ADI20 with shuffled shards across all 20 dialects."""
    from datasets import load_dataset

    ds = load_dataset("ArabicSpeech/ADI20", split=split, streaming=True)
    return _apply_stream_prep(ds, shuffle=shuffle, seed=seed, buffer_size=buffer_size)


def stream_masc(
    *, split: str = "train", shuffle: bool = True, seed: int = 42, buffer_size: int = 64
) -> Any:
    """Lazily stream MohamedRashad/MASC-Arabic in Parquet streaming mode."""
    from datasets import load_dataset

    ds = load_dataset("MohamedRashad/MASC-Arabic", split=split, streaming=True)
    return _apply_stream_prep(ds, shuffle=shuffle, seed=seed, buffer_size=buffer_size)


def stream_sada22(
    *, split: str = "train", shuffle: bool = True, seed: int = 42, buffer_size: int = 64
) -> Any:
    """Lazily stream MohamedRashad/SADA22 (Gulf/Saudi) in Parquet streaming mode."""
    from datasets import load_dataset

    ds = load_dataset("MohamedRashad/SADA22", split=split, streaming=True)
    return _apply_stream_prep(ds, shuffle=shuffle, seed=seed, buffer_size=buffer_size)


def stream_fleurs_ar(*, split: str = "train") -> Any:
    """Lazily stream google/fleurs ar_eg via Parquet conversion branch (datasets>=4.0 safe)."""
    from datasets import Audio, load_dataset

    url = f"hf://datasets/google/fleurs@refs/convert/parquet/ar_eg/{split}/*.parquet"
    ds = load_dataset("parquet", data_files={split: url}, split=split, streaming=True)
    return ds.cast_column("audio", Audio(decode=False))


def stream_casablanca_benchmark(dialect: str, *, split: str = "test") -> Any:
    """Lazily stream UBC-NLP/Casablanca validation/test splits for zero-leakage eval."""
    from datasets import Audio, load_dataset

    if split not in {"validation", "test"}:
        raise ValueError("UBC-NLP/Casablanca only publishes 'validation' and 'test' splits")
    ds = load_dataset("UBC-NLP/Casablanca", dialect, split=split, streaming=True)
    return ds.cast_column("audio", Audio(decode=False))


def select_confident_dialect_rows(
    rows: Sequence[Mapping[str, Any]],
    predictions: Sequence[DialectScore],
    *,
    min_confidence: float = 0.80,
    hours_per_dialect: float = 10.0,
    target_dialects: Iterable[DialectCode] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Filter rows by DID confidence and cap each dialect at hours_per_dialect."""
    if len(rows) != len(predictions):
        raise ValueError("rows and predictions must have the same length")
    if hours_per_dialect <= 0:
        raise ValueError("hours_per_dialect must be positive")

    target_set = {d.value for d in target_dialects} if target_dialects is not None else None
    max_sec = hours_per_dialect * 3600.0
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    acc_sec: dict[str, float] = defaultdict(float)

    for row, pred in zip(rows, predictions):
        if pred.probability < min_confidence:
            continue
        code = pred.dialect.value
        if target_set is not None and code not in target_set:
            continue
        if acc_sec[code] >= max_sec:
            continue
        dur = extract_audio_duration_sec(row)
        if dur <= 0:
            continue
        item = dict(row)
        item["dialect"] = code
        item["duration_sec"] = dur
        buckets[code].append(item)
        acc_sec[code] += dur

    return dict(buckets)
