"""Whisper + PEFT LoRA fine-tuning loop for Specialist and Pooled Adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from voxarabica.preprocessing.normalize import NormalizationMode, normalize_arabic


@dataclass(frozen=True)
class ASRLoraTrainConfig:
    """Hyperparameters for Whisper LoRA fine-tuning."""

    base_model_id: str = "openai/whisper-large-v3-turbo"
    adapter_name: str = "egy"
    output_dir: Path = Path("checkpoints/asr_lora/egy")
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj")
    learning_rate: float = 1e-4
    warmup_steps: int = 100
    max_steps: int = 600
    eval_steps: int = 150
    per_device_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    early_stopping_patience: int = 3
    apply_spec_augment: bool = True
    gradient_checkpointing: bool = True
    seed: int = 42


def whisper_base_dtype_name(use_cuda: bool) -> str:
    """Return 'float32' so AMP fp16=True matches input/LoRA dtypes during evaluate()/generate()."""
    # Loading frozen base in FP16 with FP32 LoRA/inputs crashes inside conv1 during generate()
    # outside autocast; gradient checkpointing + batch_size=2 keeps FP32 base well within T4 VRAM.
    _ = use_cuda
    return "float32"


def cast_trainable_params_to_fp32(model: Any) -> int:
    """Keep trainable LoRA weights in FP32 while frozen Whisper base stays FP16 for AMP stability."""
    cast_count = 0
    for param in model.parameters():
        if getattr(param, "requires_grad", False):
            param.data = param.data.float()
            cast_count += 1
    return cast_count


def build_whisper_lora_kwargs(config: ASRLoraTrainConfig) -> dict[str, Any]:
    """Build PEFT LoraConfig kwargs for Whisper without Seq2Seq input_ids wrapping."""
    return {
        "r": config.lora_r,
        "lora_alpha": config.lora_alpha,
        "lora_dropout": config.lora_dropout,
        "target_modules": list(config.target_modules),
        "bias": "none",
    }


def sanitize_token_ids(ids: Any, pad_token_id: int) -> np.ndarray:
    """Replace negative ignore/pad indices (-100, -1) before tokenizer batch_decode."""
    if isinstance(ids, tuple):
        ids = ids[0]
    arr = np.asarray(ids)
    return np.where(arr >= 0, arr, pad_token_id)


def train_whisper_lora(config: ASRLoraTrainConfig, train_ds: Any, val_ds: Any) -> Path:
    """Fine-tune one compact Whisper LoRA adapter with on-the-fly mel extraction."""
    from datasets import Audio
    import jiwer
    from peft import LoraConfig, get_peft_model
    import torch
    from transformers import (
        EarlyStoppingCallback,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    processor = WhisperProcessor.from_pretrained(
        config.base_model_id, language="arabic", task="transcribe"
    )
    use_cuda = torch.cuda.is_available()
    base_dtype = getattr(torch, whisper_base_dtype_name(use_cuda))
    model = WhisperForConditionalGeneration.from_pretrained(
        config.base_model_id,
        torch_dtype=base_dtype,
        low_cpu_mem_usage=True,
    )
    model.generation_config.language = "arabic"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False
    model.config.apply_spec_augment = config.apply_spec_augment

    lora_cfg = LoraConfig(**build_whisper_lora_kwargs(config))
    model = get_peft_model(model, lora_cfg)
    cast_trainable_params_to_fp32(model)
    if config.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    train_cast = train_ds.cast_column("audio", Audio(sampling_rate=16_000))
    val_cast = val_ds.cast_column("audio", Audio(sampling_rate=16_000))

    def _collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        input_feats = [
            {
                "input_features": processor.feature_extractor(
                    np.asarray(f["audio"]["array"], dtype=np.float32),
                    sampling_rate=int(f["audio"]["sampling_rate"]),
                ).input_features[0]
            }
            for f in features
        ]
        batch = processor.feature_extractor.pad(input_feats, return_tensors="pt")
        label_feats = [
            {
                "input_ids": processor.tokenizer(
                    normalize_arabic(str(f["text"]), mode=NormalizationMode.STRICT),
                    truncation=True,
                    max_length=448,
                ).input_ids
            }
            for f in features
        ]
        labels_batch = processor.tokenizer.pad(label_feats, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch

    def _compute_metrics(pred: Any) -> dict[str, float]:
        pad_id = int(processor.tokenizer.pad_token_id)
        pred_ids = sanitize_token_ids(pred.predictions, pad_id)
        label_ids = sanitize_token_ids(pred.label_ids, pad_id)
        hyps = [
            normalize_arabic(s, mode=NormalizationMode.STRICT)
            for s in processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        ]
        refs = [
            normalize_arabic(s, mode=NormalizationMode.STRICT)
            for s in processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        ]
        pairs = [(r, h) for r, h in zip(refs, hyps) if r]
        if not pairs:
            return {"wer": 1.0, "cer": 1.0}
        clean_refs, clean_hyps = zip(*pairs)
        return {
            "wer": float(jiwer.wer(list(clean_refs), list(clean_hyps))),
            "cer": float(jiwer.cer(list(clean_refs), list(clean_hyps))),
        }

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=config.per_device_batch_size,
        per_device_eval_batch_size=config.per_device_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_steps=config.warmup_steps,
        max_steps=config.max_steps,
        predict_with_generate=True,
        generation_max_length=225,
        eval_strategy="steps",
        eval_steps=config.eval_steps,
        save_strategy="steps",
        save_steps=config.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        fp16=use_cuda,
        gradient_checkpointing=config.gradient_checkpointing,
        gradient_checkpointing_kwargs=(
            {"use_reentrant": False} if config.gradient_checkpointing else None
        ),
        max_grad_norm=1.0,
        logging_steps=50,
        seed=config.seed,
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_cast,
        eval_dataset=val_cast,
        data_collator=_collate,
        processing_class=processor.feature_extractor,
        compute_metrics=_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=config.early_stopping_patience)],
    )
    trainer.train()
    if use_cuda:
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        print(f"Peak CUDA VRAM allocated ({config.adapter_name}): {peak_gb:.2f} GiB", flush=True)

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    metrics = trainer.evaluate()
    (out_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "config": {
                    **asdict(config),
                    "output_dir": str(out_dir),
                    "target_modules": list(config.target_modules),
                },
                "eval_metrics": metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return adapter_dir


def export_merged_for_ct2(base_model_id: str, adapter_dir: Path | str, out_dir: Path | str) -> Path:
    """Merge a trained LoRA adapter into Whisper weights for ct2-transformers-converter."""
    from peft import PeftModel
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    base = WhisperForConditionalGeneration.from_pretrained(base_model_id, torch_dtype=torch.float16)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(target))
    WhisperProcessor.from_pretrained(base_model_id).save_pretrained(str(target))
    return target
