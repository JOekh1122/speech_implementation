"""Subprocess pre-flight check verifying Kaggle runtime, checkpoint, streaming, Lisan v2, and Whisper LoRA."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

from voxarabica.did.models import (
    LisanV2DialectIdentifier,
    classify_batch_lisan_v2,
    resolve_did_checkpoint,
)
from voxarabica.router import canonicalize_dialect


def _print_env_diagnostics() -> None:
    import datasets
    import huggingface_hub
    import peft
    import torch
    import transformers
    import voxarabica

    print(f"Python: {sys.executable}")
    print(f"voxarabica: {voxarabica.__file__}")
    print(
        f"torch={torch.__version__} (cuda={torch.cuda.is_available()}), "
        f"transformers={transformers.__version__}, huggingface_hub={huggingface_hub.__version__}, "
        f"datasets={datasets.__version__}, peft={peft.__version__}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a fast subprocess pre-flight check before full Kaggle ASR/eval runs."
    )
    parser.add_argument(
        "--target-did-dir",
        type=Path,
        default=Path("/kaggle/working/checkpoints/did_mhubert147/best"),
        help="Destination path where the Notebook 1 mHuBERT-147 checkpoint will be materialized.",
    )
    parser.add_argument(
        "--skip-whisper-smoke",
        action="store_true",
        help="Skip the 2-step Whisper LoRA FP16 AMP smoke test.",
    )
    parser.add_argument(
        "--whisper-smoke-model",
        default="openai/whisper-large-v3-turbo",
        help="Whisper checkpoint to smoke-test under T4 VRAM (defaults to the full target backbone).",
    )
    args = parser.parse_args()

    _print_env_diagnostics()

    # [1/5] Materialize or verify Notebook 1 DID checkpoint
    did_ckpt = resolve_did_checkpoint(
        [Path("/kaggle/working"), Path("/kaggle/input")],
        args.target_did_dir,
    )
    print(f"[1/5] DID checkpoint OK: {did_ckpt}", flush=True)

    # [2/5] Verify Casablanca country aliases
    for country in (
        "Algeria",
        "Egypt",
        "UAE",
        "Jordan",
        "Mauritania",
        "Morocco",
        "Palestine",
        "Yemen",
    ):
        canonicalize_dialect(country)
    print("[2/5] All 8 Casablanca country aliases OK", flush=True)

    # [3/5] Verify open HF streaming corpora under installed huggingface_hub / datasets
    from voxarabica.data.splits import (
        stream_casablanca_benchmark,
        stream_fleurs_ar,
        stream_masc,
        stream_sada22,
    )

    next(iter(stream_fleurs_ar(split="train")))
    print("  - FLEURS stream OK", flush=True)
    next(iter(stream_sada22(shuffle=False)))
    print("  - SADA22 stream OK", flush=True)
    next(iter(stream_masc(shuffle=False)))
    print("  - MASC stream OK", flush=True)
    next(iter(stream_casablanca_benchmark("Egypt", split="test")))
    print("  - Casablanca stream OK", flush=True)
    print("[3/5] All 4 streaming corpora OK", flush=True)

    # [4/5] Verify Lisan v2 remote code under installed transformers
    lisan = LisanV2DialectIdentifier()
    dummy_waves = [
        np.zeros(24_000, dtype=np.float32),
        np.ones(24_000, dtype=np.float32) * 0.01,
    ]
    preds = classify_batch_lisan_v2(dummy_waves, did_model=lisan, batch_size=2)
    assert len(preds) == 2
    print(
        f"[4/5] Lisan v2 remote code OK: {[(p.dialect.value, round(p.probability, 3)) for p in preds]}",
        flush=True,
    )

    # [5/5] 2-step Whisper LoRA + FP16 base + FP32 LoRA + gradient checkpointing smoke test
    if args.skip_whisper_smoke:
        print("[5/5] Whisper LoRA smoke test skipped (--skip-whisper-smoke)", flush=True)
    else:
        from datasets import Audio, Dataset
        import torch
        from voxarabica.asr.train import ASRLoraTrainConfig, train_whisper_lora

        smoke_dir = Path("/tmp/whisper_smoke")
        smoke_rows = [
            {
                "audio": {"array": np.zeros(16_000, dtype=np.float32), "sampling_rate": 16_000},
                "text": "مرحبا بكم",
            }
            for _ in range(4)
        ]
        smoke_ds = Dataset.from_list(smoke_rows).cast_column("audio", Audio(sampling_rate=16_000))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            train_whisper_lora(
                ASRLoraTrainConfig(
                    base_model_id=args.whisper_smoke_model,
                    adapter_name="smoke",
                    output_dir=smoke_dir,
                    max_steps=2,
                    eval_steps=2,
                    warmup_steps=0,
                    per_device_batch_size=2,
                    gradient_accumulation_steps=1,
                    gradient_checkpointing=True,
                ),
                smoke_ds,
                smoke_ds,
            )
        finally:
            shutil.rmtree(smoke_dir, ignore_errors=True)
        vram_note = (
            f" (peak VRAM: {torch.cuda.max_memory_allocated() / (1024**3):.2f} GiB)"
            if torch.cuda.is_available()
            else ""
        )
        print(
            f"[5/5] 2-step {args.whisper_smoke_model} LoRA smoke test OK{vram_note}",
            flush=True,
        )

    print("ALL 5 PRE-FLIGHT CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
