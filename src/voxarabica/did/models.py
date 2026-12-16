"""Swappable DID inference adapters: Pipeline A (mHuBERT/HuBERT) and Pipeline B (Lisan v2)."""

from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np

from voxarabica.preprocessing.audio import PreparedUtterance
from voxarabica.router import DialectCode, DialectScore, canonicalize_dialect


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def aggregate_window_logits(
    logits_list: Sequence[np.ndarray],
    id2label: Mapping[int | str, str],
) -> list[DialectScore]:
    """Convert per-window raw logits into sorted canonical DialectScores."""
    if not logits_list:
        raise ValueError("logits_list must be non-empty")

    probs_per_window = np.stack(
        [_softmax(np.asarray(row, dtype=np.float64).ravel()) for row in logits_list],
        axis=0,
    )
    mean_probs = np.mean(probs_per_window, axis=0)

    merged: dict[DialectCode, float] = defaultdict(float)
    for idx, prob in enumerate(mean_probs):
        raw_label = id2label.get(idx) if idx in id2label else id2label.get(str(idx))
        if raw_label is None:
            continue
        try:
            canon = canonicalize_dialect(raw_label)
        except ValueError:
            continue
        merged[canon] += float(prob)

    if not merged:
        raise ValueError("No id2label entries mapped to canonical DialectCode values")

    total = sum(merged.values())
    normalized = [
        DialectScore(dialect=dialect, probability=(score / total if total > 0 else 0.0))
        for dialect, score in merged.items()
    ]
    return sorted(normalized, key=lambda s: s.probability, reverse=True)


class _HuggingFaceAudioDIDBase:
    """Shared lazy-loading HuggingFace audio classification DID runner."""

    def __init__(
        self,
        *,
        model_id: str,
        backend_name: str,
        trust_remote_code: bool = False,
        device: str | None = None,
        max_windows: int = 8,
    ) -> None:
        self.model_id = model_id
        self.backend_name = backend_name
        self.trust_remote_code = trust_remote_code
        self._requested_device = device
        self.max_windows = max_windows
        self._extractor = None
        self._model = None
        self._device: str | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self._device = self._requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._extractor = AutoFeatureExtractor.from_pretrained(
            self.model_id, trust_remote_code=self.trust_remote_code
        )
        self._model = AutoModelForAudioClassification.from_pretrained(
            self.model_id,
            trust_remote_code=self.trust_remote_code,
            torch_dtype=torch.float32,
        ).to(self._device)
        self._model.eval()

    def identify(self, utterance: PreparedUtterance) -> list[DialectScore]:
        """Score Utterance across DID windows and return sorted DialectScores."""
        if not utterance.is_speech or not utterance.did_windows:
            return []
        self._ensure_loaded()
        import torch

        assert self._extractor is not None and self._model is not None and self._device is not None
        windows = [w for w in utterance.did_windows[: self.max_windows] if len(w) > 0]
        if not windows:
            return []

        target_sr = getattr(self._extractor, "sampling_rate", utterance.sample_rate)
        inputs = self._extractor(
            windows,
            sampling_rate=target_sr,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.inference_mode():
            logits = self._model(**inputs).logits.detach().cpu().numpy()

        return aggregate_window_logits(list(logits), self._model.config.id2label)


class MHubertDialectIdentifier(_HuggingFaceAudioDIDBase):
    """Pipeline A: VoxArabica Freeze-and-Thaw mHuBERT-147 / HuBERT DID backend."""

    def __init__(
        self,
        model_id: str = "utter-project/mhubert-147",
        *,
        device: str | None = None,
        max_windows: int = 8,
    ) -> None:
        super().__init__(
            model_id=model_id,
            backend_name="mhubert_147",
            trust_remote_code=False,
            device=device,
            max_windows=max_windows,
        )


class LisanV2DialectIdentifier(_HuggingFaceAudioDIDBase):
    """Pipeline B: masterofaudio2077/Lisan_v2_Dialect_Classification (20-class ADI-20)."""

    def __init__(
        self,
        model_id: str = "masterofaudio2077/Lisan_v2_Dialect_Classification",
        *,
        device: str | None = None,
        max_windows: int = 4,
    ) -> None:
        super().__init__(
            model_id=model_id,
            backend_name="lisan_v2",
            trust_remote_code=True,
            device=device,
            max_windows=max_windows,
        )
