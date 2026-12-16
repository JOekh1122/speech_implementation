"""Whisper + PEFT LoRA fine-tuning loop for Specialist and Pooled Adapters."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Any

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
    warmup_steps: int = 500
    max_steps: int = 3000
    eval_steps: int = 250
    per_device_batch_size: int = 8
    gradient_accumulation_steps: int = 2
    early_stopping_patience: int = 5
    apply_spec_augment: bool = True
    seed: int = 42


def train_whisper_lora(config: ASRLoraTrainConfig, train_ds: Any, val_ds: Any) -> Path:
    """Fine-tune one compact Whisper LoRA adapter and monitor validation WER."""
    import jiwer
    import numpy as np
    from peft import LoraConfig, get_peft_model
    import torch
    from transformers import (
        EarlyStoppingCallback,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    processor = WhisperProcessor.from_pretrained(
        config.base_model_id, language="arabic", task="transcribe"
    )
    model = WhisperForConditionalGeneration.from_pretrained(
        config.base_model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model.generation_config.language = "arabic"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False
    model.config.apply_spec_augment = config.apply_spec_augment

    lora_cfg = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.target_modules),
        bias="none",
        task_type="SEQ_2_SEQ_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    def _prepare(batch: dict[str, Any]) -> dict[str, Any]:
        arrays = [np.asarray(a["array"], dtype=np.float32) for a in batch["audio"]]
        rates = [int(a["sampling_rate"]) for a in batch["audio"]]
        feats = [
            processor.feature_extractor(arr, sampling_rate=sr).input_features[0]
            for arr, sr in zip(arrays, rates)
        ]
        texts = [normalize_arabic(str(t), mode=NormalizationMode.STRICT) for t in batch["text"]]
        labels = processor.tokenizer(texts, truncation=True, max_length=448).input_ids
        return {"input_features": feats, "labels": labels}

    train_proc = train_ds.map(_prepare, batched=True, remove_columns=train_ds.column_names)
    val_proc = val_ds.map(_prepare, batched=True, remove_columns=val_ds.column_names)

    def _collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        input_feats = [{"input_features": f["input_features"]} for f in features]
        batch = processor.feature_extractor.pad(input_feats, return_tensors="pt")
        label_feats = [{"input_ids": f["labels"]} for f in features]
        labels_batch = processor.tokenizer.pad(label_feats, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch

    def _compute_metrics(pred: Any) -> dict[str, float]:
        pred_ids = pred.predictions
        label_ids = np.where(pred.label_ids != -100, pred.label_ids, processor.tokenizer.pad_token_id)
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
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        seed=config.seed,
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_proc,
        eval_dataset=val_proc,
        data_collator=_collate,
        processing_class=processor.feature_extractor,
        compute_metrics=_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=config.early_stopping_patience)],
    )
    trainer.train()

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
