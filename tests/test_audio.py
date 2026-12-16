"""Tests for Utterance audio preprocessing, VAD trimming, and windowing (Seam 2)."""

import numpy as np
import pytest

from voxarabica.preprocessing.audio import (
    PreparedUtterance,
    SpeechSegment,
    prepare_utterance,
)


class FakeVAD:
    """Deterministic fake VAD returning preconfigured speech segments."""

    def __init__(self, segments: list[SpeechSegment]) -> None:
        self._segments = segments
        self.calls: list[tuple[int, int]] = []

    def detect_speech(self, waveform: np.ndarray, sample_rate: int) -> list[SpeechSegment]:
        self.calls.append((len(waveform), sample_rate))
        return list(self._segments)


def test_downmixes_stereo_and_resamples_48khz_to_16khz():
    sr = 48_000
    duration = 1.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    left = np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    right = np.zeros_like(left)
    stereo = np.stack([left, right], axis=1)  # (N, 2)

    prepared = prepare_utterance(stereo, sr)

    assert isinstance(prepared, PreparedUtterance)
    assert prepared.sample_rate == 16_000
    assert prepared.waveform.ndim == 1
    assert len(prepared.waveform) == 16_000
    assert prepared.is_speech is True
    assert prepared.duration_sec == pytest.approx(1.0, abs=1e-3)
    assert len(prepared.asr_chunks) == 1
    assert len(prepared.did_windows) == 1


def test_applies_vad_to_trim_silence_before_chunking():
    sr = 16_000
    waveform = np.ones(sr * 6, dtype=np.float32)
    vad = FakeVAD([SpeechSegment(start_sample=sr * 1, end_sample=sr * 4)])

    prepared = prepare_utterance(waveform, sr, vad=vad)

    assert vad.calls == [(sr * 6, sr)]
    assert prepared.is_speech is True
    assert len(prepared.waveform) == sr * 3
    assert prepared.duration_sec == pytest.approx(3.0, abs=1e-3)


def test_silence_only_utterance_marks_is_speech_false():
    sr = 16_000
    waveform = np.zeros(sr * 2, dtype=np.float32)
    vad = FakeVAD([])

    prepared = prepare_utterance(waveform, sr, vad=vad)

    assert prepared.is_speech is False
    assert len(prepared.waveform) == 0
    assert prepared.duration_sec == 0.0
    assert prepared.asr_chunks == []
    assert prepared.did_windows == []


def test_long_audio_splits_into_overlapping_asr_chunks():
    sr = 16_000
    waveform = np.ones(sr * 70, dtype=np.float32)

    prepared = prepare_utterance(waveform, sr, max_chunk_sec=30.0, stride_sec=1.0)

    assert len(prepared.asr_chunks) == 3
    assert len(prepared.asr_chunks[0]) == 30 * sr
    assert len(prepared.asr_chunks[1]) == 30 * sr
    assert all(len(c) <= 30 * sr for c in prepared.asr_chunks)


def test_extracts_did_windows_matching_optimal_duration():
    sr = 16_000
    waveform = np.ones(sr * 12, dtype=np.float32)

    prepared = prepare_utterance(waveform, sr, did_window_sec=4.69)

    win_len = round(4.69 * sr)
    assert len(prepared.did_windows) == 3
    assert len(prepared.did_windows[0]) == win_len
    assert len(prepared.did_windows[1]) == win_len
    assert len(prepared.did_windows[2]) == len(waveform) - 2 * win_len


@pytest.mark.parametrize("bad_sr", [0, -16000])
def test_invalid_sample_rate_raises_value_error(bad_sr: int):
    with pytest.raises(ValueError):
        prepare_utterance(np.ones(100, dtype=np.float32), bad_sr)


def test_empty_audio_marks_is_speech_false():
    prepared = prepare_utterance(np.array([], dtype=np.float32), 16_000)
    assert prepared.is_speech is False
    assert prepared.asr_chunks == []
    assert prepared.did_windows == []
