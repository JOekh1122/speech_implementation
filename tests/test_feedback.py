"""Tests for anonymous Silver Label feedback store (Seam 6)."""

import json
from pathlib import Path

from voxarabica.demo.feedback import FeedbackEntry, SilverLabelStore
from voxarabica.preprocessing.normalize import NormalizationMode
from voxarabica.router import AdapterTarget, DialectCode, DialectScore


def test_records_append_only_utf8_jsonl_without_pii(tmp_path: Path):
    log_path = tmp_path / "nested" / "silver_labels.jsonl"
    store = SilverLabelStore(log_path)

    entry_1 = FeedbackEntry(
        transcript="مساء الخير اهلا بكم في حلقة جديدة",
        selected_target=AdapterTarget.EGY,
        top_dialects=[
            DialectScore(DialectCode.EGY, 0.88),
            DialectScore(DialectCode.MSA, 0.12),
        ],
        did_backend="lisan_v2",
        normalization_mode=NormalizationMode.STRICT,
        flagged=False,
        duration_sec=4.2,
    )
    entry_2 = FeedbackEntry(
        transcript="عندي meeting بكرة",
        selected_target=AdapterTarget.POOLED,
        top_dialects=[DialectScore(DialectCode.JOR, 0.55)],
        did_backend="mhubert_147",
        normalization_mode=NormalizationMode.CODE_SWITCHING,
        flagged=True,
        audio_sha256="abc123",
    )

    out_path = store.record(entry_1)
    store.record(entry_2)

    assert out_path == log_path
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    raw_row = json.loads(lines[0])
    assert raw_row["transcript"] == "مساء الخير اهلا بكم في حلقة جديدة"
    assert set(raw_row.keys()) == {
        "timestamp_utc_hour",
        "transcript",
        "selected_target",
        "top_dialects",
        "did_backend",
        "normalization_mode",
        "flagged",
        "duration_sec",
        "audio_sha256",
    }
    assert raw_row["timestamp_utc_hour"].endswith(":00Z")

    loaded = store.read_all()
    assert len(loaded) == 2
    assert loaded[0].selected_target is AdapterTarget.EGY
    assert loaded[0].flagged is False
    assert loaded[1].flagged is True
    assert loaded[1].normalization_mode is NormalizationMode.CODE_SWITCHING
    assert loaded[1].audio_sha256 == "abc123"


def test_read_all_returns_empty_list_when_file_missing(tmp_path: Path):
    store = SilverLabelStore(tmp_path / "missing.jsonl")
    assert store.read_all() == []
