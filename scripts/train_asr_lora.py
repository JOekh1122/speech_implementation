"""CLI entrypoint for training Whisper LoRA Specialist or Pooled Adapters."""

from __future__ import annotations

import argparse
from pathlib import Path

from voxarabica.asr.train import ASRLoraTrainConfig, train_whisper_lora


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a Whisper PEFT LoRA dialect adapter.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--adapter-name", required=True, choices=["msa", "egy", "mor", "glf", "pooled"])
    parser.add_argument("--base-model", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--eval-steps", type=int, default=150)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()

    from datasets import load_from_disk

    ds = load_from_disk(str(args.dataset_dir))
    out_dir = args.output_dir or Path("checkpoints/asr_lora") / args.adapter_name
    cfg = ASRLoraTrainConfig(
        base_model_id=args.base_model,
        adapter_name=args.adapter_name,
        output_dir=out_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        eval_steps=args.eval_steps,
        per_device_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
    )
    adapter_dir = train_whisper_lora(cfg, ds["train"], ds["validation"])
    print(f"Saved {args.adapter_name} LoRA adapter to: {adapter_dir}")


if __name__ == "__main__":
    main()
