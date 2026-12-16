# 0001: Dual Swappable DID Backbones Behind One Seam

Status: accepted

We will implement two swappable Dialect Identifier (DID) backends behind a single `DialectIdentifier` interface: Pipeline A (`utter-project/mhubert-147` trained with VoxArabica's two-stage Freeze-and-Thaw protocol, with `facebook/hubert-base-ls960` selectable via config) and Pipeline B (`masterofaudio2077/Lisan_v2_Dialect_Classification`, 20-class ADI-20 via `trust_remote_code=True`). Both backends normalize their raw predictions into the canonical `DialectCode` taxonomy (mapping Lisan v2's `IRA` to `IRQ` and preserving `BAH`/`TUN`).

## Considered Options

- **Replace HuBERT with Lisan v2 only**: Rejected because Phase 2 requires implementing the selected paper's core architecture and training loop; skipping Freeze-and-Thaw HuBERT training risks paper-fidelity objections.
- **English-only `facebook/hubert-base-ls960` only**: Kept as an optional ablation flag rather than the default because it lacks Arabic phonetic pretraining, whereas `utter-project/mhubert-147` keeps the exact 12-layer HuBERT-base architecture while adding Arabic pretraining.

## Consequences

- Downstream routing, evaluation, and the Gradio UI remain completely agnostic to which DID backend is active.
- We gain a direct quantitative ablation (DID Macro-F1 and downstream ASR WER/CER) comparing our trained HuBERT baseline against Lisan v2 on the same test set.
- `transformers` compatibility must be pinned and verified early because `Lisan_v2_Dialect_Classification` relies on custom remote code (`modeling_adi20.py`).
