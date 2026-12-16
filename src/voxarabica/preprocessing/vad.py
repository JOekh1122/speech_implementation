"""Silero VAD adapter implementing VoiceActivityDetector with lazy torch import."""

from __future__ import annotations

import numpy as np

from voxarabica.preprocessing.audio import SpeechSegment


class SileroVAD:
    """Lazy-loading Silero Voice Activity Detection adapter."""

    def __init__(self, *, threshold: float = 0.5, min_speech_ms: int = 250) -> None:
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms
        self._model = None
        self._get_speech_timestamps = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from silero_vad import get_speech_timestamps, load_silero_vad

        self._model = load_silero_vad()
        self._get_speech_timestamps = get_speech_timestamps

    def detect_speech(self, waveform: np.ndarray, sample_rate: int) -> list[SpeechSegment]:
        """Detect speech sample spans in a 16 kHz mono float32 waveform."""
        if len(waveform) == 0:
            return []
        self._ensure_loaded()
        import torch

        tensor = torch.from_numpy(np.asarray(waveform, dtype=np.float32))
        timestamps = self._get_speech_timestamps(  # type: ignore[misc]
            tensor,
            self._model,
            sampling_rate=sample_rate,
            threshold=self.threshold,
            min_speech_duration_ms=self.min_speech_ms,
        )
        return [
            SpeechSegment(start_sample=int(seg["start"]), end_sample=int(seg["end"]))
            for seg in timestamps
        ]
