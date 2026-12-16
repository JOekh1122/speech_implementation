"""CLI launcher for the local VoxArabica++ Gradio live demonstration."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from voxarabica.asr.whisper_lora import WhisperLoraRecognizer
from voxarabica.demo.app import DemoController, build_gradio_app
from voxarabica.demo.feedback import SilverLabelStore
from voxarabica.did.models import LisanV2DialectIdentifier, MHubertDialectIdentifier
from voxarabica.preprocessing.vad import SileroVAD
from voxarabica.router import AdapterTarget


def _configure_cache_dir() -> None:
    if "HF_HOME" not in os.environ and Path("G:\\").exists():
        cache_dir = Path("G:\\hf_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(cache_dir)


def _discover_adapters(adapters_dir: Path) -> dict[AdapterTarget, Path]:
    found: dict[AdapterTarget, Path] = {}
    for target in (
        AdapterTarget.MSA,
        AdapterTarget.EGY,
        AdapterTarget.MOR,
        AdapterTarget.GLF,
        AdapterTarget.POOLED,
    ):
        cand = adapters_dir / target.value / "adapter"
        if not cand.exists():
            cand = adapters_dir / target.value
        if cand.exists():
            found[target] = cand
    return found


def main() -> None:
    _configure_cache_dir()
    parser = argparse.ArgumentParser(description="Launch VoxArabica++ Gradio Live Demo.")
    parser.add_argument("--base-model", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--adapters-dir", type=Path, default=Path("checkpoints/asr_lora"))
    parser.add_argument("--did-checkpoint", type=Path, default=Path("checkpoints/did_mhubert147/best"))
    parser.add_argument("--feedback-log", type=Path, default=Path("feedback/silver_labels.jsonl"))
    parser.add_argument("--enable-mms", action="store_true")
    parser.add_argument("--no-vad", action="store_true")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    mhubert_id = (
        str(args.did_checkpoint) if args.did_checkpoint.exists() else "utter-project/mhubert-147"
    )
    did_backends = {
        "Lisan v2 (20-Class)": LisanV2DialectIdentifier(),
        "mHuBERT-147 (Paper)": MHubertDialectIdentifier(model_id=mhubert_id),
    }
    asr = WhisperLoraRecognizer(
        base_model_id=args.base_model,
        adapter_paths=_discover_adapters(args.adapters_dir),
        enable_mms=args.enable_mms,
    )
    vad = None if args.no_vad else SileroVAD()
    store = SilverLabelStore(args.feedback_log)

    controller = DemoController(
        did_backends=did_backends,
        asr=asr,
        feedback_store=store,
        vad=vad,
    )
    app = build_gradio_app(controller)
    app.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
