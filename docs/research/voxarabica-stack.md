# VoxArabica++ Phase 2 Research Brief: Stack, Datasets, Dual-DID & LoRA ASR

**Date:** 2026-12-16  
**Project Scope:** Phase 2 implementation and optimization of **VoxArabica** ([Waheed et al., ArabicNLP 2023](https://aclanthology.org/2023.arabicnlp-1.38/)), incorporating data-efficiency insights from [Özyilmaz et al., INTERSPEECH 2025](https://www.isca-archive.org/interspeech_2025/ozyilmaz25_interspeech.html) and adding a dual-DID ablation comparing the paper's fine-tuned HuBERT DID against `masterofaudio2077/Lisan_v2_Dialect_Classification`.

---

## 1. Executive Summary, Local Hardware Baseline & Recommended Stack

### Local Environment Baseline (Verified on Current Machine)
- **Python:** `3.10.11`
- **GPU:** `NVIDIA GeForce RTX 3060 Laptop GPU` (**6,144 MiB / 6 GB VRAM**), Driver `576.40`, CUDA `12.9`
- **Storage:** `C:\` has **12.27 GB free** (of 237.41 GB); `G:\` has **84.30 GB free** (of 177.30 GB).
  - **Operational rule:** Set `HF_HOME=G:\hf_cache` (and store datasets/checkpoints on `G:\`) so HuggingFace model/dataset caches do not exhaust `C:\`.

### Recommended Stack by Hardware Tier

| Component | Tier A: Local RTX 3060 (6 GB VRAM) — Prototyping & Inference | Tier B: Cloud GPU (Colab T4 16 GB / L4 24 GB / Kaggle 2×T4) — Full Training |
| :--- | :--- | :--- |
| **DID Pipeline A (Paper Baseline)** | `utter-project/mhubert-147` or `facebook/hubert-base-ls960` (~95M params, 12 layers), FP16/BF16, batch size 8–16 + gradient accumulation | Same backbone, Freeze-and-Thaw schedule (freeze initial steps → thaw upper layers), larger audio batches |
| **DID Pipeline B (Enhanced)** | `masterofaudio2077/Lisan_v2_Dialect_Classification` (~358M params, FP32/FP16 inference ~1.5 GB VRAM) | Same (used frozen for inference/ablation or optional fine-tuning) |
| **ASR Backbone + Adapters** | `openai/whisper-small` (~244M params) + 4-bit/FP16 **PEFT LoRA** adapters (`r=16–32`) | `openai/whisper-large-v3-turbo` (~809M params, 4 decoder layers) + **PEFT LoRA** (or `whisper-small` full vs. LoRA comparison) |
| **Fast Live Demo Serving** | `faster-whisper` (CTranslate2 `float16`/`int8_float16`) + `silero-vad` | `faster-whisper` (`float16`) + `silero-vad` |
| **Evaluation & UI** | `jiwer` (`wer`, `cer`, `process_words`) + Gradio | Same |

**Key Strategic Takeaway:** Because the local RTX 3060 Laptop GPU has **6 GB VRAM**, `openai/whisper-small` (~244M) with LoRA and `mHuBERT-147` / `HuBERT-base` (~95M) can train and run locally, while `openai/whisper-large-v3-turbo` (~809M) fits comfortably for **inference/demo** locally (and trains comfortably via QLoRA/LoRA on a 16–24 GB Colab/Kaggle GPU).

---

## 2. `Lisan_v2_Dialect_Classification` Technical Profile & 18↔20 Class Mapping

**Primary Source:** [`masterofaudio2077/Lisan_v2_Dialect_Classification`](https://huggingface.co/masterofaudio2077/Lisan_v2_Dialect_Classification)

### Technical Specifications
- **Task:** Spoken Arabic Dialect Identification (`audio-classification`).
- **Base Encoder:** Fine-tuned from [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (FastConformer encoder with rotary position embeddings, QK normalization, SwiGLU, RMSNorm + grouped-query attention decoder in base model; ~450M params in base).
- **Parameters:** **~358M** parameters (~1/5th the size of Lisan v1 at 1.9B).
- **License:** `apache-2.0`.
- **Reported Accuracy:**
  - **92.0 Macro-F1** on balanced ADI test sets (up from 88.9 for Lisan v1).
  - **67.1 Macro-F1** on out-of-domain 20-way **NADI 2025** audio (~96% retention of v1's score at 1/5th the size).
- **Custom Code Requirement:** Requires `trust_remote_code=True` because the repository defines its classification head and forward pass in `modeling_adi20.py`.
- **Audio Preprocessing & Inference Pattern:**
  - Resample audio to `extractor.sampling_rate` (typically 16 kHz mono; verified dynamically via `AutoFeatureExtractor.from_pretrained(model_id)`).
  - Long clips should be clipped/windowed (e.g., max 30s window or sliding ~5s windows) before passing `padding=True, return_attention_mask=True, return_tensors="pt"`.
  - Load with `AutoModelForAudioClassification.from_pretrained(model_id, trust_remote_code=True, dtype="float32")` (note: check `transformers` version compatibility with `modeling_adi20.py` and `dtype`/`torch_dtype`).

### Supported 20 Classes & Canonical Mapping (VoxArabica 18 ↔ Lisan v2 20)

Lisan v2 uses the **ADI-20** label taxonomy (19 dialects + MSA), extending VoxArabica's 18-class taxonomy (ADI-17 + MSA) by adding **Bahraini (`BAH`)** and **Tunisian (`TUN`)**.

> **Note:** Exact integer keys in `model.config.id2label` must be read dynamically from `config.json` at runtime rather than hardcoding integer IDs.

| Canonical Code | Dialect / Variety | In VoxArabica (18-class)? | In Lisan v2 (20-class)? | Downstream ASR Routing Target (Recommended) |
| :--- | :--- | :---: | :---: | :--- |
| `MSA` | Modern Standard Arabic | Yes (`MSA`) | Yes (`MSA`) | Specialist `MSA` adapter |
| `EGY` | Egyptian | Yes (`Egyptian`) | Yes (`EGY`) | Specialist `EGY` adapter |
| `MOR` | Moroccan | Yes (`Moroccan`) | Yes (`MOR`) | Specialist `MOR` adapter |
| `ALG` | Algerian | Yes (`Algerian`) | Yes (`ALG`) | Maghrebi / Pooled multi-dialect adapter |
| `TUN` | Tunisian | **No** | Yes (`TUN`) | Maghrebi / Pooled multi-dialect adapter |
| `MAU` | Mauritanian (Hassaniya) | Yes (`Mauritanian`) | Yes (`MAU`) | Pooled multi-dialect adapter |
| `LIB` | Libyan | Yes (`Libyan`) | Yes (`LIB`) | Pooled multi-dialect adapter |
| `JOR` | Jordanian | Yes (`Jordanian`) | Yes (`JOR`) | Levantine / Pooled multi-dialect adapter |
| `LEB` | Lebanese | Yes (`Lebanese`) | Yes (`LEB`) | Levantine / Pooled multi-dialect adapter |
| `PAL` | Palestinian | Yes (`Palestinian`) | Yes (`PAL`) | Levantine / Pooled multi-dialect adapter |
| `SYR` | Syrian | Yes (`Syrian`) | Yes (`SYR`) | Levantine / Pooled multi-dialect adapter |
| `IRQ` | Iraqi | Yes (`Iraqi`) | Yes (`IRA`) | Iraqi / Pooled multi-dialect adapter |
| `KSA` | Saudi | Yes (`Saudi`) | Yes (`KSA`) | Gulf / Saudi (`SADA`) or Pooled adapter |
| `KUW` | Kuwaiti | Yes (`Kuwaiti`) | Yes (`KUW`) | Gulf / Pooled multi-dialect adapter |
| `OMA` | Omani | Yes (`Omani`) | Yes (`OMA`) | Gulf / Pooled multi-dialect adapter |
| `QAT` | Qatari | Yes (`Qatari`) | Yes (`QAT`) | Gulf / Pooled multi-dialect adapter |
| `UAE` | Emirati | Yes (`Emirati`) | Yes (`UAE`) | Gulf / Pooled multi-dialect adapter |
| `BAH` | Bahraini | **No** | Yes (`BAH`) | Gulf / Pooled multi-dialect adapter |
| `SUD` | Sudanese | Yes (`Sudanese`) | Yes (`SUD`) | Pooled multi-dialect adapter |
| `YEM` | Yemeni | Yes (`Yemeni`) | Yes (`YEM`) | Pooled multi-dialect adapter |

*(Tip: Note `IRA` in ADI-20/Lisan v2 vs. `IRQ` ISO-like naming; normalize both to a single canonical `DialectCode` enum inside the DID adapter seam.)*

---

## 3. Open Arabic Speech Datasets on HuggingFace (≥ 10 Hours Requirement)

The Phase 2 rubric ([Final Project (1).pdf](file:///c:/Users/LENOVO/Desktop/Speech_Implementation/refreneces/Final%20Project%20(1).pdf)) requires **≥ 10 hours** of real speech data. Since original MGB-2/3/5 require external QCRI/ELRA agreements, below is the verified HuggingFace landscape:

| Dataset Repo ID | Task Fit | Dialects / Varieties | Approximate Size | License | Format & `datasets>=4.0` Status | Caveats |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [`MohamedRashad/MASC-Arabic`](https://huggingface.co/datasets/MohamedRashad/MASC-Arabic) | **ASR + DID** | Multi-dialectal YouTube Arabic (Egyptian, Levantine, Iraqi, Maghrebi, Gulf, MSA) | ~1,000 hours total (16 kHz) | Check dataset card / original MASC terms | **Parquet** (supports streaming) | YouTube-derived subtitle alignment; inspect exact dialect column values before splitting |
| [`MohamedRashad/SADA22`](https://huggingface.co/datasets/MohamedRashad/SADA22) | **ASR (Gulf/Saudi)** | Saudi dialects + MSA (SBA TV broadcasts) | ~667 hours (~647h train, ~20h dev/test) | `CC-BY-NC-SA-4.0` | **Parquet** (supports streaming) | Broadcast domain; strong complement for Gulf/KSA |
| [`UBC-NLP/Casablanca`](https://huggingface.co/datasets/UBC-NLP/Casablanca) | **ASR Eval / Benchmark** | 8 dialects: `Algeria`, `Egypt`, `UAE`, `Jordan`, `Mauritania`, `Morocco`, `Palestine`, `Yemen` | ~48 hours across 8 dialects (~6h/dialect) | `CC-BY-NC-ND-4.0` | **Parquet**, open (non-gated) | **Validation & Test splits only** (no public `train` split); ideal as an unseen multi-dialect benchmark! |
| [`ArabicSpeech/ADI20`](https://huggingface.co/datasets/ArabicSpeech/ADI20) / [`ArabicSpeech/ADI17`](https://huggingface.co/datasets/ArabicSpeech/ADI17) | **DID** | 20 varieties (`ADI20`) / 17 dialects (`ADI17`) | `ADI17`: ~1.01M rows (~263 GB); `ADI20`: includes **`ADI-20-53h`** subset | Research / benchmark terms (verify card) | **Parquet** + viewer on HF | Great for training Pipeline A HuBERT DID using the 53h subset without downloading 263 GB |
| [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) (`ar_eg`) | **ASR (MSA-accented / EGY)** | Modern Standard Arabic read by Egyptian speakers (`ar_eg`) | ~12 hours (`train` + `validation` + `test`) | Check FLEURS card (`CC-BY-4.0` upstream) | Uses legacy script `fleurs.py`; load via `refs/convert/parquet` in `datasets>=4.0` (or pin `datasets<4.0`) | Read speech; small and clean for sanity checks |
| Common Voice Arabic (`mozilla-foundation/common_voice_11_0` .. `17_0`) | **ASR (MSA)** | Primarily MSA | ~40h train/val + ~13h test (CV 16.1) | `CC0-1.0` (historical) | Official CV 17+ moved to **Mozilla Data Collective**; legacy HF scripts fail on `datasets>=4.0` unless using Parquet mirrors or `datasets<4.0` | Check access token / MDC download before relying on it |

### Recommended ≥ 10-Hour Open Training + Evaluation Strategy (Target: ~35–55 Hours Total)
1. **DID Training (Pipeline A — HuBERT Freeze-and-Thaw):**
   - Stream/sample **15–30 hours** balanced across dialects from **`ArabicSpeech/ADI20` (`ADI-20-53h`)** (or `MohamedRashad/MASC-Arabic` dialect subsets), split **disjointly by speaker/channel** into 80/10/10 train/val/test.
2. **ASR Fine-Tuning (Shared Whisper + LoRA Adapters):**
   - **MSA Specialist:** `google/fleurs` (`ar_eg`, ~10h train/val) + MSA subset of `MASC-Arabic` (or Common Voice Arabic Parquet mirror, ~10–15h).
   - **Egyptian (`EGY`) Specialist:** `MohamedRashad/MASC-Arabic` Egyptian subset (10–20h, matching Özyilmaz et al.'s 20h cap).
   - **Moroccan (`MOR`) / Maghrebi Specialist:** `MASC-Arabic` Maghrebi subset (up to 17–20h).
   - **Gulf (`KSA`/`GLF`) Specialist (Bonus over paper!):** `MohamedRashad/SADA22` sampled 10–20h.
   - **Pooled Multi-Dialect Fallback Adapter:** Balanced mix (e.g., 4–5h per dialect across EGY, LEV, GLF, IRQ, MOR + MSA = ~25h), echoing Özyilmaz et al. (2025).
3. **Unseen Multi-Dialect Evaluation Benchmark:**
   - Evaluate both DID (Pipeline A vs. Pipeline B) and ASR ablations on **`UBC-NLP/Casablanca` (`test` splits)** + held-out speaker-disjoint splits from `MASC-Arabic` / `SADA22`. Because `Casablanca` has no public training split, zero data leakage is guaranteed!

---

## 4. Pipeline A DID Backbones (HuBERT vs. mHuBERT-147 vs. MMS-300M)

| HuggingFace Model ID | Architecture | Params | Transformer Layers | Sample Rate | Arabic Pretraining | Mapping to VoxArabica's Freeze-and-Thaw |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| [`facebook/hubert-base-ls960`](https://huggingface.co/facebook/hubert-base-ls960) | HuBERT Base | ~95M | **12** (0–11) | 16 kHz | None (LibriSpeech 960h English) | Faithful base reproduction; scale `Thaw Depth` proportionally (freeze layers `0–1`, thaw `2–11`, or freeze `0–2`, thaw `3–11`). Fits easily on 6 GB VRAM. |
| [`utter-project/mhubert-147`](https://huggingface.co/utter-project/mhubert-147) | Multilingual HuBERT | ~95M | **12** (0–11) | 16 kHz | **Yes** (part of 90,430h across 147 languages incl. `ar`; `CC-BY-NC-SA-4.0`) | Drop-in HuBERT-base-compatible upgrade! Same 12-layer Freeze-and-Thaw mechanics, but pre-trained on Arabic phonetics. |
| [`facebook/mms-300m`](https://huggingface.co/facebook/mms-300m) | Wav2Vec 2.0 (MMS) | ~300M | **24** (0–23) | 16 kHz | **Yes** (1,400+ languages incl. Arabic) | Matches the exact 24-layer indexing (`0–2` frozen, `3–23` thawed) reported in VoxArabica's Table 1 / Fig. 2, at ~3× higher VRAM cost. |

> **Recommendation:** Use **`facebook/hubert-base-ls960`** (pure paper baseline) or **`utter-project/mhubert-147`** (Arabic-aware HuBERT drop-in) for Pipeline A training on 6 GB–16 GB GPUs, keeping the 2-stage Freeze-and-Thaw protocol (freeze backbone for initial warmup steps while the linear classification head aligns, then unfreeze layers above `Thaw Depth`). Note that VoxArabica's exact `0..23` layer indices assume a 24-layer (`large`) encoder; for 12-layer `base` encoders, document the proportional mapping (`0–1` frozen, `2–11` thawed).

---

## 5. Shared Whisper + PEFT LoRA Adapter Routing & Fast Decoding Stack

### Whisper Backbones
- **[`openai/whisper-small`](https://huggingface.co/openai/whisper-small):** ~244M params, 12 encoder + 12 decoder layers (`d_model=768`), `apache-2.0` license. Fast to fine-tune locally on 6 GB VRAM; directly matches Özyilmaz et al. (2025).
- **[`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo):** ~809M params, full `large-v3` encoder + pruned **4-layer decoder**, `mit` license. Dramatically faster decoding than `large-v2`/`large-v3` while retaining high Arabic capacity.

### PEFT LoRA Configuration & Runtime Hot-Swapping
- **Training (`peft`):**
  - Wrap `WhisperForConditionalGeneration` with `LoraConfig(r=16..32, lora_alpha=32..64, target_modules=["q_proj", "v_proj", "k_proj", "out_proj"], lora_dropout=0.05, bias="none", task_type="SEQ_2_SEQ_LM")` (optionally add `fc1, fc2` if VRAM allows, or restrict to decoder layers via regex).
  - Save each dialect adapter (`msa`, `egy`, `mor`, `glf`, `pooled`) as a tiny adapter directory (~10–30 MB instead of 1–3 GB per full checkpoint).
- **Single-Backbone Multi-Dialect Serving:**
  - Load one base Whisper model once into VRAM, wrap with `PeftModel.from_pretrained(base_model, "adapters/pooled", adapter_name="pooled")`, and register additional specialists via `model.load_adapter("adapters/egy", adapter_name="egy")`, etc.
  - Inside the Dialect Router, switch dialects in O(1) without reloading the backbone using `model.set_adapter(selected_dialect)` (or `with model.disable_adapter():` for zero-shot baseline comparison).
  - **Caveat to verify in code:** When using `Seq2SeqTrainer` or `generate()` with `PeftModel` on Whisper, pass `forced_decoder_ids=None` / `language="arabic"`, `task="transcribe"` cleanly in `generation_config` to avoid legacy `forced_decoder_ids` warnings/conflicts in recent `transformers`.

### Fast Serving, VAD, Evaluation & Optional LM
- **Fast Serving (`faster-whisper` + `ct2-transformers-converter`):**
  - After training a LoRA adapter, export standalone fast checkpoints via `peft_model.merge_and_unload()` → `save_pretrained(...)` → `ct2-transformers-converter --model <merged_dir> --output_dir <ct2_dir> --copy_files tokenizer.json preprocessor_config.json --quantization float16` (or `int8_float16` for 6 GB GPUs).
  - Load with `faster_whisper.WhisperModel(ct2_dir, device="cuda", compute_type="float16")` and enable `vad_filter=True` (built-in **Silero VAD**).
  - *Trade-off:* CTranslate2 merges a single adapter per directory (great for benchmarking latency/RTF or hosting the top 1–2 demo models), whereas `PeftModel` (`set_adapter`) excels at serving 5+ hot-swappable adapters inside 6 GB VRAM.
- **Standalone VAD (`silero-vad`):** Can also run *before* the DID stage (`pip install silero-vad` or `torch.hub.load("snakers4/silero-vad", "silero_vad")`) so silent segments do not corrupt DID logits or trigger Whisper hallucination loops.
- **Evaluation (`jiwer`):** Use `jiwer.wer`, `jiwer.cer`, and `jiwer.process_words(refs, hyps)` to extract exact Substitutions, Deletions, Insertions, and Hits after applying the shared `ArabicNormalizer`.
- **Optional LM Integration (`pyctcdecode` + `kenlm`):** Recommended primarily if implementing an XLS-R / Wav2Vec2 CTC MSA baseline (for CTC beam-search + KenLM shallow fusion); on Windows, `kenlm` C++ wheel installation can be tricky (often easier in Linux/Colab or via prebuilt wheels).

---

## 6. Known Pitfalls, Version Traps & Unresolved Questions for Step 2 (`/grill-with-docs`)

1. **`datasets >= 4.0` Legacy Script Breakage:** `google/fleurs` and older `mozilla-foundation/common_voice_*` repos use Python loading scripts that raise `RuntimeError: Dataset scripts are no longer supported` on `datasets >= 4.0`. **Mitigation:** Prefer Parquet-native datasets (`MASC-Arabic`, `SADA22`, `UBC-NLP/Casablanca`, `ArabicSpeech/ADI20`) and load `google/fleurs` via `refs/convert/parquet` (or pin `datasets<4.0` if needed).
2. **Lisan v2 `trust_remote_code=True` & `transformers` Pinning:** Custom `modeling_adi20.py` depends on specific `transformers` internal classes; test loading `masterofaudio2077/Lisan_v2_Dialect_Classification` in our target environment on Day 1 and pin the working `transformers` version in `requirements.txt`.
3. **Speaker Overlap & YouTube Noise in `MASC-Arabic`:** `MASC` does not guarantee clean speaker-disjoint splits out of the box; verify available channel/speaker metadata columns when streaming and enforce channel-disjoint train/val/test splits.
4. **Disk & VRAM Budget Locally:** Keep `HF_HOME` on `G:\` (84.3 GB free, vs. 12.27 GB on `C:\`) and decide in `/grill-with-docs` whether training runs locally on the RTX 3060 6 GB (`whisper-small` + LoRA + `mHuBERT-147`) or on Colab/Kaggle (`whisper-large-v3-turbo` + LoRA).
5. **Dual Normalization Consistency:** Never compare a strict-normalized hypothesis against an unnormalized reference; enforce one parameterized `ArabicNormalizer(mode="strict" | "code_switching")` across training, inference, and `jiwer` evaluation.

---

## 7. Primary Sources & References

- **VoxArabica Paper (ArabicNLP 2023):** https://aclanthology.org/2023.arabicnlp-1.38/ (also in [2023.arabicnlp-1.38.pdf](file:///c:/Users/LENOVO/Desktop/Speech_Implementation/refreneces/2023.arabicnlp-1.38.pdf))
- **Multi-Dialectal Whisper Fine-Tuning (Özyilmaz et al., INTERSPEECH 2025):** https://www.isca-archive.org/interspeech_2025/ozyilmaz25_interspeech.html
- **Lisan v2 DID Model:** https://huggingface.co/masterofaudio2077/Lisan_v2_Dialect_Classification
- **Cohere Transcribe 2.0 Nano Base:** https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano
- **HuBERT Base:** https://huggingface.co/facebook/hubert-base-ls960
- **Multilingual HuBERT (mHuBERT-147):** https://huggingface.co/utter-project/mhubert-147
- **Meta MMS-300M:** https://huggingface.co/facebook/mms-300m
- **Whisper Small & Large-v3-Turbo:** https://huggingface.co/openai/whisper-small | https://huggingface.co/openai/whisper-large-v3-turbo
- **Datasets:**
  - `UBC-NLP/Casablanca`: https://huggingface.co/datasets/UBC-NLP/Casablanca
  - `MohamedRashad/MASC-Arabic`: https://huggingface.co/datasets/MohamedRashad/MASC-Arabic
  - `MohamedRashad/SADA22`: https://huggingface.co/datasets/MohamedRashad/SADA22
  - `ArabicSpeech/ADI20` & `ADI17`: https://huggingface.co/datasets/ArabicSpeech/ADI20 | https://huggingface.co/datasets/ArabicSpeech/ADI17
  - `google/fleurs` (Parquet loading discussion): https://huggingface.co/datasets/google/fleurs
- **Tooling Docs:**
  - PEFT LoRA (`LoraConfig`, `load_adapter`, `set_adapter`, `merge_and_unload`): https://huggingface.co/docs/peft
  - Faster-Whisper & CTranslate2 converter: https://github.com/SYSTRAN/faster-whisper
  - Silero VAD: https://github.com/snakers4/silero-vad | https://pypi.org/project/silero-vad/
  - JiWER (`wer`, `cer`, `process_words`): https://jitsi.github.io/jiwer/
  - pyctcdecode: https://pypi.org/project/pyctcdecode/
