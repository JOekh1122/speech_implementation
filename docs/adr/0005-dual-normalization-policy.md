# 0005: Dual Normalization Policy (Strict vs. Code-Switching)

Status: accepted

We will centralize all Arabic text cleaning inside one shared `Normalization Policy` component offering two explicit modes: **Strict Mode** (exact VoxArabica rules: strip punctuation except `%` and `@`, remove *tashkeel*/hamzas/maddas, convert Eastern numerals `٠–٩` to Western `0–9`, and drop all Latin characters) and **Code-Switching Mode** (preserves Latin tokens and basic spacing for Arabic-English/French speech). All model training and quantitative WER/CER benchmarks must use Strict Mode on both references and hypotheses, while the Gradio demo exposes Code-Switching Mode as a live user toggle.

## Considered Options

- **Strict Mode only (original VoxArabica)**: Rejected for live inference because stripping Latin characters makes the system blind to ubiquitous Arabic-English/French code-switching.
- **Separate ad-hoc regexes in training and evaluation scripts**: Rejected because mismatched normalizers between training and `jiwer` scoring artificially inflate or skew WER/CER.

## Consequences

- Apples-to-apples benchmark fairness against VoxArabica's normalization standard is preserved.
- The live demo directly mitigates the Code-Switching Bias identified in Phase 1.
