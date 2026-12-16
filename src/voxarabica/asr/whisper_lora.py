"""Shared Whisper + hot-swappable PEFT LoRA recognizer and zero-shot fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from voxarabica.preprocessing.audio import PreparedUtterance
from voxarabica.router import AdapterTarget


@dataclass(frozen=True)
class DecodingConfig:
    """Beam search or greedy decoding controls for Whisper ASR inference."""

    strategy: str = "beam"
    num_beams: int = 5
    repetition_penalty: float = 1.1
    no_repeat_ngram_size: int = 3
    max_new_tokens: int = 225

    def to_generate_kwargs(self) -> dict[str, object]:
        """Convert to transformers.GenerationMixin keyword arguments."""
        if self.strategy not in {"beam", "greedy"}:
            raise ValueError(f"Unsupported decoding strategy: {self.strategy!r}")
        beams = self.num_beams if self.strategy == "beam" else 1
        return {
            "num_beams": max(1, beams),
            "do_sample": False,
            "repetition_penalty": self.repetition_penalty,
            "no_repeat_ngram_size": self.no_repeat_ngram_size,
            "max_new_tokens": self.max_new_tokens,
        }


def stitch_chunk_transcripts(chunks: Sequence[str], *, max_overlap_words: int = 5) -> str:
    """Join overlapping ASR chunk strings while trimming duplicate boundary words."""
    merged_words: list[str] = []
    for chunk in chunks:
        words = chunk.strip().split()
        if not words:
            continue
        if not merged_words:
            merged_words.extend(words)
            continue
        overlap = 0
        limit = min(max_overlap_words, len(merged_words), len(words))
        for k in range(limit, 0, -1):
            if merged_words[-k:] == words[:k]:
                overlap = k
                break
        merged_words.extend(words[overlap:])
    return " ".join(merged_words)


class WhisperLoraRecognizer:
    """One shared Whisper backbone hot-swapping tiny dialect LoRA adapters."""

    def __init__(
        self,
        *,
        base_model_id: str = "openai/whisper-large-v3-turbo",
        adapter_paths: Mapping[AdapterTarget, Path | str] | None = None,
        decoding: DecodingConfig | None = None,
        device: str | None = None,
        enable_mms: bool = False,
        mms_model_id: str = "facebook/mms-1b-all",
    ) -> None:
        self.base_model_id = base_model_id
        self.adapter_paths: dict[AdapterTarget, Path] = {
            k: Path(v) for k, v in (adapter_paths or {}).items() if Path(v).exists()
        }
        self.decoding = decoding or DecodingConfig()
        self._requested_device = device
        self.enable_mms = enable_mms
        self.mms_model_id = mms_model_id

        self._processor = None
        self._model = None
        self._is_peft = False
        self._loaded_adapters: set[str] = set()
        self._device: str | None = None
        self._dtype = None

        self._mms_processor = None
        self._mms_model = None

    def _ensure_whisper_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self._device = self._requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._dtype = torch.float16 if self._device == "cuda" else torch.float32

        self._processor = WhisperProcessor.from_pretrained(self.base_model_id)
        base_model = WhisperForConditionalGeneration.from_pretrained(
            self.base_model_id,
            torch_dtype=self._dtype,
            low_cpu_mem_usage=True,
        ).to(self._device)

        if self.adapter_paths:
            from peft import PeftModel

            items = list(self.adapter_paths.items())
            first_target, first_path = items[0]
            peft_model = PeftModel.from_pretrained(
                base_model, str(first_path), adapter_name=first_target.value
            )
            self._loaded_adapters.add(first_target.value)
            for target, path in items[1:]:
                peft_model.load_adapter(str(path), adapter_name=target.value)
                self._loaded_adapters.add(target.value)
            self._model = peft_model
            self._is_peft = True
        else:
            self._model = base_model
            self._is_peft = False

        self._model.eval()

    def _ensure_mms_loaded(self) -> None:
        if self._mms_model is not None:
            return
        import torch
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        device = self._requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._mms_processor = AutoProcessor.from_pretrained(self.mms_model_id, target_lang="ara")
        self._mms_model = Wav2Vec2ForCTC.from_pretrained(self.mms_model_id).to(device)
        self._mms_model.load_adapter("ara")
        self._mms_model.eval()

    def _transcribe_mms(self, utterance: PreparedUtterance) -> str:
        if not self.enable_mms:
            return "[MMS zero-shot disabled on 6GB preset; pass --enable-mms to load facebook/mms-1b-all]"
        self._ensure_mms_loaded()
        import torch

        assert self._mms_processor is not None and self._mms_model is not None
        device = next(self._mms_model.parameters()).device
        texts: list[str] = []
        for chunk in utterance.asr_chunks:
            inputs = self._mms_processor(
                chunk, sampling_rate=utterance.sample_rate, return_tensors="pt"
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.inference_mode():
                logits = self._mms_model(**inputs).logits
            pred_ids = torch.argmax(logits, dim=-1)
            texts.append(self._mms_processor.batch_decode(pred_ids)[0])
        return stitch_chunk_transcripts(texts)

    def _run_whisper_chunks(self, utterance: PreparedUtterance) -> str:
        import torch

        assert self._processor is not None and self._model is not None
        gen_kwargs = self.decoding.to_generate_kwargs()
        chunk_texts: list[str] = []
        for chunk in utterance.asr_chunks:
            inputs = self._processor(
                chunk,
                sampling_rate=utterance.sample_rate,
                return_tensors="pt",
            )
            input_features = inputs.input_features.to(device=self._device, dtype=self._dtype)
            with torch.inference_mode():
                pred_ids = self._model.generate(
                    input_features=input_features,
                    language="arabic",
                    task="transcribe",
                    **gen_kwargs,
                )
            text = self._processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
            chunk_texts.append(text)
        return stitch_chunk_transcripts(chunk_texts)

    def transcribe(self, utterance: PreparedUtterance, target: AdapterTarget) -> str:
        """Transcribe Utterance chunks using the requested adapter or zero-shot baseline."""
        if not utterance.is_speech or not utterance.asr_chunks:
            return ""
        if target is AdapterTarget.ZERO_SHOT_MMS:
            return self._transcribe_mms(utterance)

        self._ensure_whisper_loaded()
        assert self._model is not None

        if not self._is_peft:
            return self._run_whisper_chunks(utterance)

        if target is AdapterTarget.ZERO_SHOT_WHISPER or target.value not in self._loaded_adapters:
            with self._model.disable_adapter():
                return self._run_whisper_chunks(utterance)

        self._model.set_adapter(target.value)
        return self._run_whisper_chunks(utterance)
