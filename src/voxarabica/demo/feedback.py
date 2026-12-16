"""Privacy-preserving Silver Label JSONL feedback store."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path

from voxarabica.preprocessing.normalize import NormalizationMode
from voxarabica.router import AdapterTarget, DialectCode, DialectScore


def _utc_hour_bucket() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:00Z")


@dataclass(frozen=True)
class FeedbackEntry:
    """Anonymous Silver Label record storing zero user or filesystem PII."""

    transcript: str
    selected_target: AdapterTarget
    top_dialects: list[DialectScore] = field(default_factory=list)
    did_backend: str = "unknown"
    normalization_mode: NormalizationMode = NormalizationMode.STRICT
    flagged: bool = False
    duration_sec: float | None = None
    audio_sha256: str | None = None
    timestamp_utc_hour: str = field(default_factory=_utc_hour_bucket)

    def to_record_dict(self) -> dict[str, object]:
        """Serialize strictly allow-listed anonymous fields."""
        return {
            "timestamp_utc_hour": self.timestamp_utc_hour,
            "transcript": self.transcript,
            "selected_target": self.selected_target.value,
            "top_dialects": [
                {"dialect": s.dialect.value, "probability": round(float(s.probability), 6)}
                for s in self.top_dialects
            ],
            "did_backend": self.did_backend,
            "normalization_mode": self.normalization_mode.value,
            "flagged": bool(self.flagged),
            "duration_sec": (
                round(float(self.duration_sec), 3) if self.duration_sec is not None else None
            ),
            "audio_sha256": self.audio_sha256,
        }

    @classmethod
    def from_record_dict(cls, row: dict[str, object]) -> FeedbackEntry:
        """Deserialize a stored JSONL dictionary into a typed FeedbackEntry."""
        raw_scores = row.get("top_dialects", [])
        scores = [
            DialectScore(
                dialect=DialectCode(str(item["dialect"])),
                probability=float(item["probability"]),
            )
            for item in raw_scores  # type: ignore[union-attr]
        ]
        duration = row.get("duration_sec")
        sha = row.get("audio_sha256")
        return cls(
            transcript=str(row["transcript"]),
            selected_target=AdapterTarget(str(row["selected_target"])),
            top_dialects=scores,
            did_backend=str(row["did_backend"]),
            normalization_mode=NormalizationMode(str(row["normalization_mode"])),
            flagged=bool(row["flagged"]),
            duration_sec=float(duration) if duration is not None else None,
            audio_sha256=str(sha) if sha is not None else None,
            timestamp_utc_hour=str(row["timestamp_utc_hour"]),
        )


class SilverLabelStore:
    """Append-only UTF-8 JSONL store for anonymous Silver Label harvesting."""

    def __init__(self, log_path: Path | str) -> None:
        self.log_path = Path(log_path)

    def record(self, entry: FeedbackEntry) -> Path:
        """Append one FeedbackEntry as a UTF-8 JSON line and return log_path."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(entry.to_record_dict(), ensure_ascii=False)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(payload + "\n")
        return self.log_path

    def read_all(self) -> list[FeedbackEntry]:
        """Load all recorded FeedbackEntry items, or [] if the store does not exist."""
        if not self.log_path.exists():
            return []
        entries: list[FeedbackEntry] = []
        with self.log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    entries.append(FeedbackEntry.from_record_dict(json.loads(stripped)))
        return entries
