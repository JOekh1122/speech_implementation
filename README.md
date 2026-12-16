# VoxArabica++ — Dialect-Aware Arabic ASR (Phase 2 Implementation)

Implementation and architectural optimization of **VoxArabica** ([Waheed et al., ArabicNLP 2023](https://aclanthology.org/2023.arabicnlp-1.38/)), synthesizing balanced dialect pooling from [Özyilmaz et al. (INTERSPEECH 2025)](https://www.isca-archive.org/interspeech_2025/ozyilmaz25_interspeech.html).

## Architecture Overview

```text
                        ┌─► Pipeline A: mHuBERT-147 (Freeze-and-Thaw) ─┐
Raw Audio + Silero VAD ─┤                                              ├─► Confidence-Gated Router (τ = 0.65)
                        └─► Pipeline B: Lisan v2 (20-Class ADI-20) ────┘          │
                                                                                  ├─► Confident & Covered → Specialist LoRA (MSA / EGY / MOR / GLF)
                                                                                  └─► Uncertain / Uncovered → Balanced Pooled LoRA (14h fallback)
                                                                                                (shared openai/whisper-large-v3-turbo backbone)
```

Key enhancements over the original paper:
- **Dual Swappable DID (`src/voxarabica/did/`)**: Faithful **Freeze-and-Thaw** training on `utter-project/mhubert-147` (Pipeline A) vs. `masterofaudio2077/Lisan_v2_Dialect_Classification` (Pipeline B) unified via canonical 20-class `DialectCode` mapping.
- **Single-Backbone Whisper + Hot-Swappable LoRA (`src/voxarabica/asr/`)**: Replaces multiple multi-gigabyte checkpoints with one frozen `openai/whisper-large-v3-turbo` (`whisper-small` supported) and 5 tiny (~25 MB) PEFT LoRA adapters (`MSA`, `EGY`, `MOR`, `GLF`, `POOLED`).
- **Confidence-Gated Router (`src/voxarabica/router.py`)**: Prevents *Dialect Clash* by routing low-confidence (`< τ`) or uncovered dialects to the `POOLED` adapter instead of forcing an uncertain specialist.
- **Silero VAD + Chunking + Dual Normalization (`src/voxarabica/preprocessing/`)**: Filters silence loops, slices >30s utterances, and provides both **Strict** (paper-exact) and **Code-Switching** (Latin-preserving) normalization modes.
- **Rigorous Evaluation & Privacy-Preserving Silver Labels (`src/voxarabica/evaluation/`, `src/voxarabica/demo/`)**: Corpus WER/CER, S/D/I breakdown, per-dialect breakdown, DID Macro-F1, and PII-free JSONL feedback logging.

See [GLOSSARY.md](GLOSSARY.md) and `docs/adr/` for domain terminology and architecture decisions.

---

## 1. Local Dev & CPU Test Suite (Fast, Zero GPU Weights Needed)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --cache-dir G:\pip_cache -e ".[dev]"
.\.venv\Scripts\pytest -v
```

---

## 2. Cloud GPU Training (Colab / Kaggle — 0 GB Home Dataset Download)

Run the two thin notebooks in `notebooks/` on a Colab T4/L4 or Kaggle 2×T4 GPU:
1. [notebooks/01_colab_train_did.ipynb](notebooks/01_colab_train_did.ipynb) — Streams balanced `ArabicSpeech/ADI20` (15–20h), trains Pipeline A (`mHuBERT-147` Freeze-and-Thaw), outputs `did_mhubert147_best.zip`.
2. [notebooks/02_colab_train_asr_lora.ipynb](notebooks/02_colab_train_asr_lora.ipynb) — Streams 10h×4 specialists + 14h pooled + `UBC-NLP/Casablanca` test benchmark, trains all 5 LoRA adapters, runs the ablation + threshold sweep, and zips `voxarabica_lora_and_results.zip`.

---

## 3. Local Live Gradio Demo (RTX 3060 6 GB VRAM)

Keep HuggingFace caches on `G:\` (protects `C:\` disk space):

```powershell
$env:HF_HOME = "G:\hf_cache"
.\.venv\Scripts\python.exe -m pip install --cache-dir G:\pip_cache -e ".[ml]"
.\.venv\Scripts\python.exe scripts\run_demo.py
```

*(Unzip `did_mhubert147_best.zip` and `voxarabica_lora_and_results.zip` into `checkpoints/` before launching; without adapters, the UI automatically runs in Whisper zero-shot mode so you can still test the front-end immediately.)*
