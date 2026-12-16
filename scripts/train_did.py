"""CLI entrypoint for training Pipeline A DID (mHuBERT-147 / HuBERT Freeze-and-Thaw)."""

from __future__ import annotations

import argparse
from pathlib import Path

from voxarabica.did.train import DIDTrainConfig, train_did_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VoxArabica Pipeline A DID model.")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Saved DatasetDict path.")
    parser.add_argument("--model-id", default="utter-project/mhubert-147")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/did_mhubert147"))
    parser.add_argument("--freeze-steps", type=int, default=192)
    parser.add_argument("--thaw-depth", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--max-steps", type=int, default=5000)
    args = parser.parse_args()

    from datasets import load_from_disk

    ds = load_from_disk(str(args.dataset_dir))
    config = DIDTrainConfig(
        model_id=args.model_id,
        output_dir=args.output_dir,
        freeze_steps=args.freeze_steps,
        thaw_depth=args.thaw_depth,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
    )
    best_dir = train_did_model(config, ds["train"], ds["validation"])
    print(f"Saved best DID checkpoint to: {best_dir}")


if __name__ == "__main__":
    main()
