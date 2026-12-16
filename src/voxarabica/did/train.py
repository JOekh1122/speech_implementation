"""Pipeline A DID training loop using VoxArabica's Freeze-and-Thaw schedule."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from voxarabica.did.freeze_thaw import (
    FreezeThawController,
    TrainingStage,
    compute_dynamic_batch_size,
)


@dataclass(frozen=True)
class DIDTrainConfig:
    """Hyperparameters for Freeze-and-Thaw HuBERT/mHuBERT-147 DID training."""

    model_id: str = "utter-project/mhubert-147"
    output_dir: Path = Path("checkpoints/did_mhubert147")
    freeze_steps: int = 192
    thaw_depth: int = 2
    learning_rate: float = 5e-5
    target_batch_sec: float = 75.0
    window_sec: float = 4.69
    max_steps: int = 3000
    eval_steps: int = 250
    warmup_steps: int = 150
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    seed: int = 42


def build_freeze_thaw_callback(
    model: Any,
    *,
    freeze_steps: int = 192,
    thaw_depth: int = 2,
) -> Any:
    """Create a HuggingFace TrainerCallback driving Freeze-and-Thaw on step boundaries."""
    from transformers import TrainerCallback

    base = getattr(model, getattr(model, "base_model_prefix", "hubert"), model)
    feature_mods = [
        mod
        for mod in (getattr(base, "feature_extractor", None), getattr(base, "feature_projection", None))
        if mod is not None
    ]
    encoder_layers = list(base.encoder.layers)
    head_mods = [
        mod
        for mod in (getattr(model, "projector", None), getattr(model, "classifier", None))
        if mod is not None
    ]

    controller = FreezeThawController(
        encoder_layers=encoder_layers,
        head_modules=head_mods,
        freeze_steps=freeze_steps,
        thaw_depth=thaw_depth,
        feature_modules=feature_mods,
    )

    class _FreezeThawTrainerCallback(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):  # type: ignore[override]
            prev = controller.stage
            curr = controller.on_step_begin(state.global_step)
            if prev is TrainingStage.FROZEN and curr is TrainingStage.THAWED:
                print(
                    f"[FreezeThaw] Step {state.global_step}: Thawed encoder layers "
                    f"{thaw_depth}..{len(encoder_layers) - 1}",
                    flush=True,
                )
            return control

    return _FreezeThawTrainerCallback()


def train_did_model(config: DIDTrainConfig, train_ds: Any, val_ds: Any) -> Path:
    """Fine-tune mHuBERT-147/HuBERT on canonical Dialect Codes with Freeze-and-Thaw."""
    from datasets import Audio
    import numpy as np
    import torch
    from transformers import (
        AutoFeatureExtractor,
        AutoModelForAudioClassification,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    labels = sorted({str(d) for d in train_ds["dialect"]})
    label2id = {lbl: idx for idx, lbl in enumerate(labels)}
    id2label = {idx: lbl for lbl, idx in label2id.items()}

    extractor = AutoFeatureExtractor.from_pretrained(config.model_id)
    model = AutoModelForAudioClassification.from_pretrained(
        config.model_id,
        num_labels=len(labels),
        label2id=label2id,
        id2label=id2label,
    )

    target_sr = getattr(extractor, "sampling_rate", 16_000)
    max_samples = round(config.window_sec * target_sr)

    train_cast = train_ds.cast_column("audio", Audio(sampling_rate=target_sr))
    val_cast = val_ds.cast_column("audio", Audio(sampling_rate=target_sr))

    def _collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        arrays = [
            np.asarray(f["audio"]["array"], dtype=np.float32)[:max_samples]
            for f in features
        ]
        batch = extractor(
            arrays,
            sampling_rate=target_sr,
            max_length=max_samples,
            truncation=True,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        batch["labels"] = torch.tensor(
            [label2id[str(f["dialect"])] for f in features], dtype=torch.long
        )
        return batch

    batch_size = compute_dynamic_batch_size(
        config.window_sec, target_batch_sec=config.target_batch_sec, multiple_of=4
    )
    per_device_bs = min(batch_size, 8)
    grad_accum = max(1, batch_size // per_device_bs)

    def _compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, gold = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = float(np.mean(preds == gold))
        f1s: list[float] = []
        for cls_idx in range(len(labels)):
            tp = int(np.sum((preds == cls_idx) & (gold == cls_idx)))
            fp = int(np.sum((preds == cls_idx) & (gold != cls_idx)))
            fn = int(np.sum((preds != cls_idx) & (gold == cls_idx)))
            denom = 2 * tp + fp + fn
            f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
        return {"accuracy": acc, "macro_f1": float(np.mean(f1s))}

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=per_device_bs,
        per_device_eval_batch_size=per_device_bs,
        gradient_accumulation_steps=grad_accum,
        learning_rate=config.learning_rate,
        warmup_steps=config.warmup_steps,
        weight_decay=config.weight_decay,
        max_grad_norm=config.max_grad_norm,
        max_steps=config.max_steps,
        eval_strategy="steps",
        eval_steps=config.eval_steps,
        save_strategy="steps",
        save_steps=config.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=False,
        logging_steps=50,
        remove_unused_columns=False,
        seed=config.seed,
        report_to="none",
    )

    # Register ALL model parameters in AdamW BEFORE FreezeThawController locks Stage 1 layers,
    # otherwise layers thawed at step freeze_steps would be missing from the optimizer!
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    callback = build_freeze_thaw_callback(
        model, freeze_steps=config.freeze_steps, thaw_depth=config.thaw_depth
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_cast,
        eval_dataset=val_cast,
        data_collator=_collate,
        processing_class=extractor,
        compute_metrics=_compute_metrics,
        optimizers=(optimizer, None),
        callbacks=[callback, EarlyStoppingCallback(early_stopping_patience=5)],
    )
    trainer.train()

    best_dir = out_dir / "best"
    trainer.save_model(str(best_dir))
    extractor.save_pretrained(str(best_dir))
    metrics = trainer.evaluate()
    (out_dir / "train_summary.json").write_text(
        json.dumps(
            {"config": {**asdict(config), "output_dir": str(out_dir)}, "eval_metrics": metrics},
            indent=2,
        ),
        encoding="utf-8",
    )
    return best_dir
