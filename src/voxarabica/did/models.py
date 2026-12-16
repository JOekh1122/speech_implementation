"""Swappable DID inference adapters: Pipeline A (mHuBERT/HuBERT) and Pipeline B (Lisan v2)."""

from __future__ import annotations

from collections import defaultdict
import inspect
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable, Mapping, Sequence
import zipfile

import numpy as np

from voxarabica.preprocessing.audio import PreparedUtterance
from voxarabica.router import DialectCode, DialectScore, canonicalize_dialect


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def top_score_from_logits(
    row_logits: np.ndarray,
    id2label: Mapping[int | str, str],
) -> DialectScore:
    """Return highest-probability canonical DialectScore for a single utterance logit vector."""
    return aggregate_window_logits([row_logits], id2label)[0]


def prepare_model_inputs(
    inputs: Mapping[str, Any],
    device: str,
    forward_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Move tensor values to device, keep non-tensors untouched, and filter unexpected kwargs."""
    allowed_keys: set[str] | None = None
    if forward_fn is not None:
        try:
            params = inspect.signature(forward_fn).parameters
        except (TypeError, ValueError):
            params = {}
        if params and not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            allowed_keys = set(params.keys())

    prepared: dict[str, Any] = {}
    for key, val in inputs.items():
        if allowed_keys is not None and key not in allowed_keys:
            continue
        prepared[key] = val.to(device) if hasattr(val, "to") else val
    return prepared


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
        inputs = prepare_model_inputs(inputs, self._device, self._model.forward)

        with torch.inference_mode():
            logits = self._model(**inputs).logits.detach().cpu().numpy()

        return aggregate_window_logits(list(logits), self._model.config.id2label)

    def identify_waveforms_batch(
        self,
        waveforms_16k: Sequence[np.ndarray],
        *,
        batch_size: int = 32,
        max_sec: float = 6.0,
    ) -> list[DialectScore]:
        """Classify a batch of 16 kHz mono waveforms using canonicalized DID scores."""
        if not waveforms_16k:
            return []
        self._ensure_loaded()
        import torch

        assert self._extractor is not None and self._model is not None and self._device is not None
        target_sr = getattr(self._extractor, "sampling_rate", 16_000)
        max_samples = max(1, round(max_sec * target_sr))
        id2label = self._model.config.id2label

        results: list[DialectScore] = []
        for start in range(0, len(waveforms_16k), batch_size):
            batch_waves = [
                np.asarray(w, dtype=np.float32)[:max_samples]
                for w in waveforms_16k[start : start + batch_size]
            ]
            inputs = self._extractor(
                batch_waves,
                sampling_rate=target_sr,
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            inputs = prepare_model_inputs(inputs, self._device, self._model.forward)
            with torch.inference_mode():
                logits = self._model(**inputs).logits.detach().cpu().numpy()

            for row_logits in logits:
                results.append(top_score_from_logits(row_logits, id2label))
        return results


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


def resolve_did_checkpoint(
    search_roots: Sequence[Path | str],
    target_dir: Path | str,
    *,
    dir_hint: str = "did_mhubert147",
) -> Path:
    """Locate an existing or zipped mHuBERT DID checkpoint and materialize it into target_dir."""
    target = Path(target_dir)
    if (target / "model.safetensors").exists():
        return target

    roots = [Path(r) for r in search_roots if Path(r).exists()]
    for root in roots:
        for cand in root.rglob("model.safetensors"):
            if any(dir_hint in part for part in cand.parts):
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(cand.parent, target, dirs_exist_ok=True)
                return target

    for root in roots:
        for zpath in root.rglob(f"*{dir_hint}*.zip"):
            with tempfile.TemporaryDirectory() as tmpdir:
                with zipfile.ZipFile(zpath) as zf:
                    zf.extractall(tmpdir)
                for cand in Path(tmpdir).rglob("model.safetensors"):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(cand.parent, target, dirs_exist_ok=True)
                    return target

    searched = ", ".join(str(r) for r in search_roots)
    raise FileNotFoundError(
        f"Could not find {dir_hint!r} checkpoint (model.safetensors or *{dir_hint}*.zip) under: {searched}"
    )


def classify_batch_lisan_v2(
    waveforms_16k: Sequence[np.ndarray],
    *,
    did_model: LisanV2DialectIdentifier | None = None,
    model_id: str = "masterofaudio2077/Lisan_v2_Dialect_Classification",
    batch_size: int = 32,
    max_sec: float = 6.0,
    device: str | None = None,
) -> list[DialectScore]:
    """Classify a batch of 16 kHz mono waveforms using Lisan v2 on GPU/CPU."""
    if not waveforms_16k:
        return []
    identifier = did_model or LisanV2DialectIdentifier(model_id=model_id, device=device)
    return identifier.identify_waveforms_batch(
        waveforms_16k, batch_size=batch_size, max_sec=max_sec
    )
