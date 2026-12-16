# VoxArabica++

A dialect-aware Arabic speech recognition domain that identifies an utterance's Arabic variety before dispatching transcription to a dialect-matched or pooled recognizer. It exists to keep dialect taxonomy, routing, normalization, and evaluation language consistent across research, training, and live demonstration.

## Language

**Utterance**:
A single spoken Arabic audio input submitted for dialect identification or speech-to-text transcription.
_Avoid_: audio clip, sample, recording

**Dialect Code**:
The canonical three-letter variety identifier (such as `MSA`, `EGY`, `MOR`, `GLF`, `IRQ`, `JOR`) unifying VoxArabica's 18-class and ADI-20's 20-class taxonomies.
_Avoid_: language tag, class name, accent label

**Dialect Identifier (DID)**:
A speech classification stage that scores an Utterance across Arabic Dialect Codes and outputs ranked probabilities.
_Avoid_: classifier, accent detector, LID

**Dialect Router**:
The decision stage that selects which downstream transcription target handles an Utterance based on DID probabilities or manual user choice.
_Avoid_: dispatcher, controller, model selector

**Confidence Gate**:
The minimum top-one DID probability threshold required before trusting a Specialist Adapter instead of falling back to the Pooled Adapter.
_Avoid_: hard cutoff, threshold check

**Specialist Adapter**:
A lightweight, dialect-specific recognizer adaptation dedicated to a single target Dialect Code (`MSA`, `EGY`, `MOR`, or `GLF`).
_Avoid_: dedicated checkpoint, dialect model

**Pooled Adapter**:
A single balanced multi-dialect recognizer adaptation trained across mixed Arabic varieties to serve as the default fallback for low-confidence or uncovered dialects.
_Avoid_: generic model, fallback checkpoint

**Dialect Clash**:
Transcription corruption caused by routing speech from one dialect into a Specialist Adapter tuned for a different dialect.
_Avoid_: misrouting error, cross-dialect noise

**MSA Bias**:
Systematic substitution of Modern Standard Arabic lexicon or orthography over colloquial dialectal speech.
_Avoid_: standardization error

**Normalization Policy**:
The shared rule set governing how Arabic punctuation, diacritics, hamzas, numerals, and Latin characters are stripped or preserved prior to training and scoring.
_Avoid_: text cleaner, sanitizer

**Silver Label**:
An anonymous user-flagged or unflagged transcription outcome harvested during live use for future dataset curation without storing personal metadata.
_Avoid_: pseudo-label, feedback row

**Freeze-and-Thaw**:
A two-stage fine-tuning schedule that freezes a pre-trained speech encoder while the classification head aligns, then unfreezes upper encoder layers down to a chosen depth.
_Avoid_: two-stage training, warmup unfreezing
