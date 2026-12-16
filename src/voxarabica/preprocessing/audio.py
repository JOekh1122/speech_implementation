"""Utterance audio preprocessing: mono downmix, 16 kHz resampling, VAD, and windowing."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np
from scipy.signal import resample_poly


@dataclass(frozen=True)
class SpeechSegment:
    """Inclusive-exclusive sample span of detected speech at target sample rate."""

    start_sample: int
    end_sample: int


class VoiceActivityDetector(Protocol):
    """Protocol for injectable Voice Activity Detection adapters."""

    def detect_speech(self, waveform: np.ndarray, sample_rate: int) -> list[SpeechSegment]:
        """Return speech segments as sample spans within the 16 kHz mono waveform."""


@dataclass(frozen=True)
class PreparedUtterance:
    """Preprocessed 16 kHz mono Utterance ready for DID and ASR routing."""

    waveform: np.ndarray
    sample_rate: int
    duration_sec: float
    is_speech: bool
    asr_chunks: list[np.ndarray]
    did_windows: list[np.ndarray]


def _to_mono_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        channel_axis = 1 if arr.shape[1] <= arr.shape[0] else 0
        return arr.mean(axis=channel_axis, dtype=np.float32)
    raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")


def _slice_asr_chunks(
    waveform: np.ndarray,
    sample_rate: int,
    max_chunk_sec: float,
    stride_sec: float,
) -> list[np.ndarray]:
    if max_chunk_sec <= 0 or stride_sec < 0 or stride_sec >= max_chunk_sec:
        raise ValueError("Require max_chunk_sec > 0 and 0 <= stride_sec < max_chunk_sec")
    chunk_len = max(1, round(max_chunk_sec * sample_rate))
    if len(waveform) <= chunk_len:
        return [waveform]
    step = max(1, chunk_len - round(stride_sec * sample_rate))
    chunks: list[np.ndarray] = []
    start = 0
    while start < len(waveform):
        end = min(len(waveform), start + chunk_len)
        chunks.append(waveform[start:end])
        if end >= len(waveform):
            break
        start += step
    return chunks


def _slice_did_windows(
    waveform: np.ndarray,
    sample_rate: int,
    did_window_sec: float,
) -> list[np.ndarray]:
    if did_window_sec <= 0:
        raise ValueError("did_window_sec must be positive")
    win_len = max(1, round(did_window_sec * sample_rate))
    return [waveform[i : i + win_len] for i in range(0, len(waveform), win_len)]


def prepare_utterance(
    audio: np.ndarray,
    sample_rate: int,
    *,
    vad: VoiceActivityDetector | None = None,
    target_sr: int = 16_000,
    max_chunk_sec: float = 30.0,
    stride_sec: float = 1.0,
    did_window_sec: float = 4.69,
) -> PreparedUtterance:
    """Convert raw audio to mono 16 kHz, trim silence via VAD, and slice ASR/DID windows."""
    if sample_rate <= 0 or target_sr <= 0:
        raise ValueError(f"Sample rates must be positive; got {sample_rate} -> {target_sr}")

    mono = _to_mono_float32(audio)
    if len(mono) == 0:
        return PreparedUtterance(
            waveform=mono,
            sample_rate=target_sr,
            duration_sec=0.0,
            is_speech=False,
            asr_chunks=[],
            did_windows=[],
        )

    if sample_rate != target_sr:
        gcd = math.gcd(target_sr, sample_rate)
        mono = resample_poly(mono, target_sr // gcd, sample_rate // gcd).astype(np.float32)

    if vad is not None:
        segments = vad.detect_speech(mono, target_sr)
        pieces = [
            mono[max(0, seg.start_sample) : min(len(mono), seg.end_sample)]
            for seg in segments
            if seg.end_sample > seg.start_sample
        ]
        pieces = [p for p in pieces if len(p) > 0]
        if not pieces:
            return PreparedUtterance(
                waveform=np.array([], dtype=np.float32),
                sample_rate=target_sr,
                duration_sec=0.0,
                is_speech=False,
                asr_chunks=[],
                did_windows=[],
            )
        mono = np.concatenate(pieces).astype(np.float32)

    return PreparedUtterance(
        waveform=mono,
        sample_rate=target_sr,
        duration_sec=float(len(mono)) / float(target_sr),
        is_speech=True,
        asr_chunks=_slice_asr_chunks(mono, target_sr, max_chunk_sec, stride_sec),
        did_windows=_slice_did_windows(mono, target_sr, did_window_sec),
    )
