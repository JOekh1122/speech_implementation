# 0004: Open Streamed HuggingFace Datasets and Hybrid Compute Workflow

Status: accepted

We will source all training and evaluation data from open, Parquet-native HuggingFace corpora via `streaming=True`—capturing ~15–20h balanced from `ArabicSpeech/ADI20` for DID, 40h of specialist speech (`10h` each across `MSA`, `EGY`, `MOR`, `GLF`) plus ~14h balanced pooled speech from `MohamedRashad/MASC-Arabic`, `MohamedRashad/SADA22`, and `google/fleurs` (Parquet revision) with speaker/channel-disjoint splits, and `UBC-NLP/Casablanca` test splits as a zero-leakage multi-dialect benchmark (~12–15 GB total local footprint instead of ~308+ GB full repos). Heavy fine-tuning runs will execute on Cloud GPUs (Colab T4/L4 or Kaggle 2×T4) via thin `notebooks/` wrappers over `src/voxarabica/`, while local development, testing, evaluation, and the live Gradio demo run on the local RTX 3060 6 GB Laptop GPU with `HF_HOME` pointed to `G:\` (84.3 GB free vs. 12.27 GB on `C:\`).

## Considered Options

- **Gated QCRI/LDC datasets (`MGB-2/3/5`, `ADI-17` raw)**: Rejected due to external licensing delays and 263+ GB download requirements.
- **100% local training on RTX 3060 6 GB**: Rejected for full `whisper-large-v3-turbo` multi-adapter runs because 6 GB VRAM forces tight batch/sequence compromises; kept viable locally only for `whisper-small` / `mHuBERT-147` smoke tests.

## Consequences

- Exceeds the Phase 2 ≥10h speech requirement cleanly without data-access blockers or exhausting `C:\`.
- `UBC-NLP/Casablanca` (which ships validation/test splits only) guarantees zero train/test contamination across all dialect ablations.
- A single `src/voxarabica/` Python package prevents drift between Cloud training notebooks and the local demo runtime.
