"""Tests for speaker-disjoint splitting, duration capping, pooling, and augmentations."""

import numpy as np
import pytest

from voxarabica.data.augment import add_gaussian_noise_snr, speed_perturb
from voxarabica.data.splits import (
    ShardRowGroup,
    adjacent_row_group_order,
    assemble_balanced_asr_pool,
    assign_speaker_disjoint_splits,
    build_balanced_pool,
    cap_by_duration,
    collect_balanced_dialects,
    merge_dialect_location_maps,
    merge_dialect_shard_maps,
    select_confident_dialect_rows,
    select_dialect_row_groups,
    select_dialect_shards,
    stratified_subsample,
    strided_probe_order,
)
from voxarabica.router import DialectCode, DialectScore


def test_speaker_disjoint_splits_never_leak_speakers_across_partitions():
    records = [
        {"id": i, "speaker_id": f"spk_{i // 3}", "duration_sec": 5.0}
        for i in range(60)  # 20 speakers, 3 utterances each
    ]

    splits = assign_speaker_disjoint_splits(records, train_ratio=0.7, val_ratio=0.15, seed=7)

    train_spks = {r["speaker_id"] for r in splits["train"]}
    val_spks = {r["speaker_id"] for r in splits["validation"]}
    test_spks = {r["speaker_id"] for r in splits["test"]}

    assert len(splits["train"]) + len(splits["validation"]) + len(splits["test"]) == 60
    assert train_spks.isdisjoint(val_spks)
    assert train_spks.isdisjoint(test_spks)
    assert val_spks.isdisjoint(test_spks)


def test_cap_by_duration_and_balanced_pool_respect_hour_budgets():
    egy = [{"id": f"e{i}", "duration_sec": 1800.0} for i in range(6)]  # 3h
    mor = [{"id": f"m{i}", "duration_sec": 1800.0} for i in range(4)]  # 2h

    capped = cap_by_duration(egy, max_hours=1.0, seed=1)
    assert sum(r["duration_sec"] for r in capped) == pytest.approx(3600.0)

    pooled = build_balanced_pool({"EGY": egy, "MOR": mor}, hours_per_dialect=1.0, seed=1)
    egy_sec = sum(r["duration_sec"] for r in pooled if r["dialect"] == "EGY")
    mor_sec = sum(r["duration_sec"] for r in pooled if r["dialect"] == "MOR")
    assert egy_sec == pytest.approx(3600.0)
    assert mor_sec == pytest.approx(3600.0)


def test_speed_perturb_changes_length_proportionally():
    wave = np.sin(np.linspace(0, 10, 16_000, dtype=np.float32))

    faster = speed_perturb(wave, factor=1.1)
    slower = speed_perturb(wave, factor=0.9)

    assert len(faster) == round(16_000 / 1.1)
    assert len(slower) == round(16_000 / 0.9)
    assert faster.dtype == np.float32
    with pytest.raises(ValueError):
        speed_perturb(wave, factor=0.0)


def test_add_gaussian_noise_achieves_target_snr():
    rng = np.random.default_rng(123)
    t = np.linspace(0, 1, 16_000, endpoint=False, dtype=np.float32)
    clean = np.sin(2 * np.pi * 440.0 * t).astype(np.float32)

    noisy = add_gaussian_noise_snr(clean, snr_db=20.0, rng=rng)
    noise_only = noisy - clean
    measured_snr = 10.0 * np.log10(np.mean(clean**2) / np.mean(noise_only**2))

    assert measured_snr == pytest.approx(20.0, abs=0.2)


def test_collect_balanced_dialects_caps_each_variety_and_skips_full_dialects():
    # Ordered stream: 4 EGY clips (0.5h each) followed by 4 MOR clips (0.5h each)
    stream = [
        {"dialect": "EGY", "duration_sec": 1800.0, "audio": {"bytes": b"x"}},
        {"dialect": "EGY", "duration_sec": 1800.0, "audio": {"bytes": b"x"}},
        {"dialect": "EGY", "duration_sec": 1800.0, "audio": {"bytes": b"x"}},
        {"dialect": "EGY", "duration_sec": 1800.0, "audio": {"bytes": b"x"}},
        {"dialect": "IRA", "duration_sec": 1800.0, "audio": {"bytes": b"x"}},
        {"dialect": "IRA", "duration_sec": 1800.0, "audio": {"bytes": b"x"}},
    ]

    buckets = collect_balanced_dialects(
        stream,
        hours_per_dialect=0.5,
        target_dialects=[DialectCode.EGY, DialectCode.IRQ],
        require_multi_dialect=True,
    )

    assert set(buckets.keys()) == {"EGY", "IRQ"}
    assert len(buckets["EGY"]) == 1
    assert len(buckets["IRQ"]) == 1


def test_collect_balanced_dialects_raises_if_stream_has_only_one_dialect():
    single_dialect_stream = [
        {"dialect": "BAH", "duration_sec": 1800.0, "audio": {"bytes": b"x"}}
        for _ in range(5)
    ]

    with pytest.raises(RuntimeError):
        collect_balanced_dialects(
            single_dialect_stream,
            hours_per_dialect=0.5,
            require_multi_dialect=True,
        )


def test_strided_probe_order_covers_all_indices_evenly():
    items = list(range(276))
    ordered = strided_probe_order(items, stride_buckets=25)
    assert len(ordered) == 276
    assert set(ordered) == set(items)
    # First 26 probes span the full 0..275 range rather than staying clustered at the front
    assert max(ordered[:26]) >= 250


def test_select_dialect_shards_finds_all_20_dialects_in_sorted_shards_with_few_probes():
    dialects = [d.value for d in DialectCode]
    # Build 276 sorted shards (~13-14 shards per dialect), mimicking ADI20 layout
    shard_to_dialect: dict[str, set[str]] = {}
    shard_paths: list[str] = []
    for i in range(276):
        d = dialects[min(len(dialects) - 1, (i * len(dialects)) // 276)]
        p = f"datasets/ArabicSpeech/ADI20/data/train-{i:05d}-of-00276.parquet"
        shard_paths.append(p)
        shard_to_dialect[p] = {d}

    probes = 0

    def _fake_probe(path: str) -> set[str]:
        nonlocal probes
        probes += 1
        return shard_to_dialect[path]

    selected = select_dialect_shards(
        shard_paths,
        _fake_probe,
        target_dialects=list(DialectCode),
        shards_per_dialect=2,
        max_probes=120,
    )

    assert len(selected) == 20
    assert all(len(paths) == 2 for paths in selected.values())
    assert probes <= 80


def test_select_dialect_shards_excludes_undiscovered_target_dialects():
    paths = ["s1.parquet", "s2.parquet"]
    probe_map = {"s1.parquet": {"EGY"}, "s2.parquet": {"MOR"}}

    selected = select_dialect_shards(
        paths,
        lambda p: probe_map[p],
        target_dialects=[DialectCode.EGY, DialectCode.MOR, DialectCode.OMA],
        shards_per_dialect=1,
        max_probes=10,
    )

    assert selected == {"EGY": ["s1.parquet"], "MOR": ["s2.parquet"]}
    assert "OMA" not in selected


def test_merge_dialect_shard_maps_combines_adi17_and_adi20_without_overfilling():
    adi17 = {"EGY": ["hf://adi17/egy.parquet"], "MOR": ["hf://adi17/mor.parquet"]}
    adi20 = {
        "MSA": ["hf://adi20/msa.parquet"],
        "BAH": ["hf://adi20/bah.parquet"],
        "EGY": ["hf://adi20/egy_dup.parquet"],
    }

    merged = merge_dialect_shard_maps(adi17, adi20, shards_per_dialect=1)

    assert merged == {
        "EGY": ["hf://adi17/egy.parquet"],
        "MOR": ["hf://adi17/mor.parquet"],
        "MSA": ["hf://adi20/msa.parquet"],
        "BAH": ["hf://adi20/bah.parquet"],
    }


def test_adjacent_row_group_order_radiates_within_bounds():
    assert adjacent_row_group_order(0, 5, max_groups=4) == [0, 1, 2, 3]
    assert adjacent_row_group_order(4, 5, max_groups=4) == [4, 3, 2, 1]
    assert adjacent_row_group_order(18, 24, max_groups=4) == [18, 19, 17, 20]
    assert adjacent_row_group_order(0, 0, max_groups=4) == []


def test_select_dialect_row_groups_records_exact_row_group_and_skips_missing():
    paths = ["s0.parquet", "s1.parquet"]
    probes = {
        "s0.parquet": {0: {"ALG"}, 12: {"EGY"}, 23: {"IRA"}},
        "s1.parquet": {0: {"MOR"}},
    }

    selected = select_dialect_row_groups(
        paths,
        lambda p: probes[p],
        target_dialects=[DialectCode.ALG, DialectCode.EGY, DialectCode.IRQ, DialectCode.OMA],
        locations_per_dialect=1,
        max_probes=10,
    )

    assert selected == {
        "ALG": [ShardRowGroup("s0.parquet", 0)],
        "EGY": [ShardRowGroup("s0.parquet", 12)],
        "IRQ": [ShardRowGroup("s0.parquet", 23)],
    }
    assert "OMA" not in selected


def test_merge_dialect_location_maps_preserves_first_and_fills_missing():
    m1 = {"EGY": [ShardRowGroup("hf://adi17/0.parquet", 5)]}
    m2 = {
        "EGY": [ShardRowGroup("hf://adi20/0.parquet", 0)],
        "MSA": [ShardRowGroup("hf://adi20/102.parquet", 0)],
    }
    merged = merge_dialect_location_maps(m1, m2, locations_per_dialect=1)
    assert merged == {
        "EGY": [ShardRowGroup("hf://adi17/0.parquet", 5)],
        "MSA": [ShardRowGroup("hf://adi20/102.parquet", 0)],
    }


def test_select_confident_dialect_rows_filters_low_confidence_and_caps_hours():
    rows = [
        {"id": "1", "duration_sec": 1800.0},
        {"id": "2", "duration_sec": 1800.0},
        {"id": "3", "duration_sec": 1800.0},
        {"id": "4", "duration_sec": 1800.0},
    ]
    preds = [
        DialectScore(DialectCode.EGY, 0.91),
        DialectScore(DialectCode.EGY, 0.75),  # below 0.80 -> dropped
        DialectScore(DialectCode.EGY, 0.88),  # fills 1.0h cap
        DialectScore(DialectCode.MOR, 0.85),
    ]

    out = select_confident_dialect_rows(
        rows,
        preds,
        min_confidence=0.80,
        hours_per_dialect=0.5,
        target_dialects=[DialectCode.EGY, DialectCode.MOR],
    )

    assert [r["id"] for r in out["EGY"]] == ["1"]
    assert [r["id"] for r in out["MOR"]] == ["4"]


def test_assemble_balanced_asr_pool_never_double_counts_dialects():
    msa = [{"id": f"msa_{i}", "duration_sec": 900.0} for i in range(8)]  # 2h
    ksa = [{"id": f"ksa_{i}", "duration_sec": 900.0} for i in range(8)]  # 2h
    egy = [{"id": f"egy_{i}", "duration_sec": 900.0} for i in range(8)]  # 2h
    mor = [{"id": f"mor_{i}", "duration_sec": 900.0} for i in range(4)]  # 1h

    pooled = assemble_balanced_asr_pool(
        {"MSA": msa, "KSA": ksa, "EGY": egy, "MOR": mor},
        hours_per_dialect=1.0,
        seed=42,
    )

    by_dialect = {}
    for row in pooled:
        by_dialect[row["dialect"]] = by_dialect.get(row["dialect"], 0.0) + row["duration_sec"]

    assert set(by_dialect.keys()) == {"MSA", "KSA", "EGY", "MOR"}
    for sec in by_dialect.values():
        assert sec == pytest.approx(3600.0)


def test_stratified_subsample_draws_evenly_from_unshuffled_dialects():
    records = [
        {"id": f"{d}_{i}", "dialect": d}
        for d in ("ALG", "EGY", "MOR", "YEM")
        for i in range(100)
    ]

    sampled = stratified_subsample(records, max_items=40, key="dialect", seed=42)

    assert len(sampled) == 40
    counts = {}
    for r in sampled:
        counts[r["dialect"]] = counts.get(r["dialect"], 0) + 1
    assert counts == {"ALG": 10, "EGY": 10, "MOR": 10, "YEM": 10}
