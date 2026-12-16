# 0002: Shared Whisper LoRA Architecture with Pooled Multi-Dialect Fallback

Status: accepted

We will serve one shared frozen `openai/whisper-large-v3-turbo` backbone (~809M params, 4 decoder layers; `openai/whisper-small` supported via config for fast local dev/smoke tests) paired with five hot-swappable PEFT LoRA adapters: four 10-hour Specialist Adapters (`MSA`, `EGY`, `MOR`, `GLF`) and one ~14-hour Balanced Pooled Multi-Dialect Adapter (synthesizing Özyilmaz et al., INTERSPEECH 2025). Zero-Shot Whisper and MMS remain available as baseline modes, while XLS-R + KenLM are deferred from v1 in favor of Whisper Beam Search decoding with repetition penalties.

## Considered Options

- **Full per-dialect Whisper `large-v2` checkpoints (original VoxArabica)**: Rejected because hosting 4–6 separate multi-gigabyte checkpoints exceeds our local 6 GB RTX 3060 VRAM budget and adds checkpoint-swapping latency.
- **Zero-shot Whisper/MMS as the sole fallback for uncovered dialects**: Rejected as the primary fallback because VoxArabica's own qualitative examples show severe hallucinations in zero-shot MMS/Whisper on regional dialects; zero-shot modes are retained only for comparison ablations.
- **Include XLS-R + KenLM in v1**: Deferred because Whisper consistently outperforms XLS-R on Arabic corpora, KenLM introduces Windows C++ build friction, and the Phase 2 rubric marks LM integration optional.

## Consequences

- Five dialect adaptations (~10–30 MB each) fit comfortably in 6 GB VRAM alongside a single FP16/INT8 Whisper backbone and swap in O(1) via `set_adapter`.
- Training effort focuses cleanly on five cohesive LoRA runs rather than maintaining separate model families in v1.
