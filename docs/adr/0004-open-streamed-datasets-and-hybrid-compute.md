# 0004: Open Streamed HuggingFace Datasets and Hybrid Compute Workflow

Status: accepted

We will source all training and evaluation data from open, Parquet-native HuggingFace corpora via `streaming=True` and direct Parquet row-group reads:
- **DID (`14.7–20h` balanced across 20 dialects):** Because HuggingFace `ArabicSpeech/ADI20` only hosts the 5 extension dialects (`BAH`, `JOR`, `MSA`, `SUD`, `TUN`), we combine it with `ArabicSpeech/ADI17` (which hosts the remaining 15 dialects) using targeted Parquet row-group reads without downloading full shards.
- **ASR (`40h` specialists + `~14h` balanced pooled):** `10h` `MSA` from `google/fleurs` (Parquet revision), `10h` `GLF` (`KSA`) from `MohamedRashad/SADA22`, and `10h` each of `EGY` and `MOR` extracted from dialectless `MohamedRashad/MASC-Arabic` via GPU `Lisan v2` confidence-filtered (`>= 0.80`) pseudo-labeling, plus `~13.8h` (`2.3h × 6`) evenly pooled across `{MSA, KSA, EGY, MOR, JOR, IRQ}` with speaker/channel-disjoint splits.
- **Zero-leakage Benchmark:** `UBC-NLP/Casablanca` `test` splits (`1.0h`/dialect across 8 countries, stratified-sampled) remain 100% strictly evaluation-only — neither `validation` nor `test` splits from `Casablanca` may enter training.

Heavy fine-tuning runs execute on Cloud GPUs (Colab T4/L4 or Kaggle 2×T4) via thin `notebooks/` wrappers over `src/voxarabica/`, while local development, testing, evaluation, and the live Gradio demo run on the local RTX 3060 6 GB Laptop GPU with `HF_HOME` pointed to `G:\` (84.3 GB free vs. 12.27 GB on `C:\`).

## Considered Options

- **Gated QCRI/LDC datasets (`MGB-2/3/5`, `ADI-17` raw)**: Rejected due to external licensing delays and 263+ GB download requirements.
- **100% local training on RTX 3060 6 GB**: Rejected for full `whisper-large-v3-turbo` multi-adapter runs because 6 GB VRAM forces tight batch/sequence compromises; kept viable locally only for `whisper-small` / `mHuBERT-147` smoke tests.

## Consequences

- Exceeds the Phase 2 ≥10h speech requirement cleanly without data-access blockers or exhausting `C:\`.
- `UBC-NLP/Casablanca` (which ships validation/test splits only) guarantees zero train/test contamination across all dialect ablations.
- A single `src/voxarabica/` Python package prevents drift between Cloud training notebooks and the local demo runtime.
