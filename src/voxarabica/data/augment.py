"""Lightweight NumPy/SciPy waveform augmentations for training robustness."""

from __future__ import annotations

import numpy as np


def speed_perturb(waveform: np.ndarray, factor: float) -> np.ndarray:
    """Time-stretch a 1D waveform by speed factor (>1.0 = faster/shorter)."""
    if factor <= 0:
        raise ValueError("speed factor must be positive")
    arr = np.asarray(waveform, dtype=np.float32)
    if len(arr) == 0 or factor == 1.0:
        return arr.copy()
    new_len = max(1, int(round(len(arr) / factor)))
    old_idx = np.arange(len(arr), dtype=np.float64)
    new_idx = np.linspace(0.0, len(arr) - 1, new_len, dtype=np.float64)
    return np.interp(new_idx, old_idx, arr).astype(np.float32)


def add_gaussian_noise_snr(
    waveform: np.ndarray,
    snr_db: float,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Mix white Gaussian noise into waveform at a target signal-to-noise ratio (dB)."""
    arr = np.asarray(waveform, dtype=np.float32)
    if len(arr) == 0:
        return arr.copy()
    sig_power = float(np.mean(arr**2))
    if sig_power == 0.0:
        return arr.copy()

    generator = rng or np.random.default_rng()
    noise = generator.standard_normal(len(arr)).astype(np.float32)
    noise_power = float(np.mean(noise**2))
    if noise_power == 0.0:
        return arr.copy()

    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scale = float(np.sqrt(target_noise_power / noise_power))
    return (arr + scale * noise).astype(np.float32)
