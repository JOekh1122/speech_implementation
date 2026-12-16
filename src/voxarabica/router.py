"""Canonical Dialect Code mapping and Confidence-Gated Dialect Router."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Protocol

from voxarabica.preprocessing.audio import PreparedUtterance
from voxarabica.preprocessing.normalize import NormalizationMode, normalize_arabic


class DialectCode(str, Enum):
    """Canonical 3-letter Dialect Codes unifying VoxArabica (18) and ADI-20 (20)."""

    MSA = "MSA"
    ALG = "ALG"
    BAH = "BAH"
    EGY = "EGY"
    IRQ = "IRQ"
    JOR = "JOR"
    KSA = "KSA"
    KUW = "KUW"
    LEB = "LEB"
    LIB = "LIB"
    MAU = "MAU"
    MOR = "MOR"
    OMA = "OMA"
    PAL = "PAL"
    QAT = "QAT"
    SUD = "SUD"
    SYR = "SYR"
    TUN = "TUN"
    UAE = "UAE"
    YEM = "YEM"


class AdapterTarget(str, Enum):
    """Available downstream ASR adapter / baseline targets."""

    MSA = "msa"
    EGY = "egy"
    MOR = "mor"
    GLF = "glf"
    POOLED = "pooled"
    ZERO_SHOT_WHISPER = "zero_shot_whisper"
    ZERO_SHOT_MMS = "zero_shot_mms"


class RoutingMode(str, Enum):
    """User-selectable routing mode matching and extending VoxArabica UI."""

    AUTO = "auto"
    MANUAL = "manual"
    OTHER = "other"


@dataclass(frozen=True)
class DialectScore:
    """Single ranked Dialect Code prediction and probability."""

    dialect: DialectCode
    probability: float


class DialectIdentifier(Protocol):
    """Protocol for swappable DID backends (e.g., mHuBERT-147 vs. Lisan v2)."""

    backend_name: str

    def identify(self, utterance: PreparedUtterance) -> list[DialectScore]:
        """Return DialectScores sorted descending by probability."""


class SpeechRecognizer(Protocol):
    """Protocol for swappable ASR backends (shared Whisper + LoRA adapters / zero-shot)."""

    def transcribe(self, utterance: PreparedUtterance, target: AdapterTarget) -> str:
        """Transcribe a PreparedUtterance using the requested AdapterTarget."""


@dataclass(frozen=True)
class TranscriptionResult:
    """End-to-end output of DialectRouter.route."""

    transcript: str
    selected_target: AdapterTarget
    detected_dialect: DialectCode | None
    top_dialects: list[DialectScore] = field(default_factory=list)
    used_fallback: bool = False
    did_backend: str | None = None
    alternative_transcripts: dict[AdapterTarget, str] = field(default_factory=dict)


_LABEL_ALIASES: dict[str, DialectCode] = {
    "msa": DialectCode.MSA,
    "modern standard arabic": DialectCode.MSA,
    "alg": DialectCode.ALG,
    "algeria": DialectCode.ALG,
    "algerian": DialectCode.ALG,
    "bah": DialectCode.BAH,
    "bahrain": DialectCode.BAH,
    "bahraini": DialectCode.BAH,
    "egy": DialectCode.EGY,
    "egypt": DialectCode.EGY,
    "egyptian": DialectCode.EGY,
    "irq": DialectCode.IRQ,
    "ira": DialectCode.IRQ,
    "iraq": DialectCode.IRQ,
    "iraqi": DialectCode.IRQ,
    "jor": DialectCode.JOR,
    "jordan": DialectCode.JOR,
    "jordanian": DialectCode.JOR,
    "ksa": DialectCode.KSA,
    "saudi": DialectCode.KSA,
    "saudi arabia": DialectCode.KSA,
    "saudi arabian": DialectCode.KSA,
    "kuw": DialectCode.KUW,
    "kuwait": DialectCode.KUW,
    "kuwaiti": DialectCode.KUW,
    "leb": DialectCode.LEB,
    "lebanon": DialectCode.LEB,
    "lebanese": DialectCode.LEB,
    "lib": DialectCode.LIB,
    "libya": DialectCode.LIB,
    "libyan": DialectCode.LIB,
    "mau": DialectCode.MAU,
    "mauritania": DialectCode.MAU,
    "mauritanian": DialectCode.MAU,
    "hassaniya": DialectCode.MAU,
    "mor": DialectCode.MOR,
    "morocco": DialectCode.MOR,
    "moroccan": DialectCode.MOR,
    "moroccon": DialectCode.MOR,
    "oma": DialectCode.OMA,
    "oman": DialectCode.OMA,
    "omani": DialectCode.OMA,
    "pal": DialectCode.PAL,
    "palestine": DialectCode.PAL,
    "palestinian": DialectCode.PAL,
    "qat": DialectCode.QAT,
    "qatar": DialectCode.QAT,
    "qatari": DialectCode.QAT,
    "sud": DialectCode.SUD,
    "sudan": DialectCode.SUD,
    "sudanese": DialectCode.SUD,
    "syr": DialectCode.SYR,
    "syria": DialectCode.SYR,
    "syrian": DialectCode.SYR,
    "tun": DialectCode.TUN,
    "tunisia": DialectCode.TUN,
    "tunisian": DialectCode.TUN,
    "uae": DialectCode.UAE,
    "united arab emirates": DialectCode.UAE,
    "emirati": DialectCode.UAE,
    "yem": DialectCode.YEM,
    "yemen": DialectCode.YEM,
    "yemeni": DialectCode.YEM,
}

DEFAULT_SPECIALIST_MAP: dict[DialectCode, AdapterTarget] = {
    DialectCode.MSA: AdapterTarget.MSA,
    DialectCode.EGY: AdapterTarget.EGY,
    DialectCode.MOR: AdapterTarget.MOR,
    DialectCode.KSA: AdapterTarget.GLF,
    DialectCode.KUW: AdapterTarget.GLF,
    DialectCode.OMA: AdapterTarget.GLF,
    DialectCode.QAT: AdapterTarget.GLF,
    DialectCode.UAE: AdapterTarget.GLF,
    DialectCode.BAH: AdapterTarget.GLF,
}


def canonicalize_dialect(raw_label: str) -> DialectCode:
    """Normalize raw VoxArabica (18) or Lisan v2 / ADI-20 (20) labels to DialectCode."""
    key = raw_label.strip().lower()
    if key not in _LABEL_ALIASES:
        raise ValueError(f"Unknown dialect label: {raw_label!r}")
    return _LABEL_ALIASES[key]


class DialectRouter:
    """Confidence-Gated Dialect Router dispatching Utterances to Specialist or Pooled Adapters."""

    def __init__(
        self,
        *,
        confidence_threshold: float = 0.65,
        specialist_map: Mapping[DialectCode, AdapterTarget] = DEFAULT_SPECIALIST_MAP,
        top_k: int = 5,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must lie in [0.0, 1.0]")
        self.confidence_threshold = confidence_threshold
        self.specialist_map = dict(specialist_map)
        self.top_k = top_k

    def route(
        self,
        utterance: PreparedUtterance,
        *,
        did: DialectIdentifier,
        asr: SpeechRecognizer,
        mode: RoutingMode = RoutingMode.AUTO,
        manual_dialect: DialectCode | None = None,
        normalization: NormalizationMode = NormalizationMode.STRICT,
    ) -> TranscriptionResult:
        """Identify dialect (if needed) and transcribe via confidence-gated adapter selection."""
        if not utterance.is_speech:
            return TranscriptionResult(
                transcript="",
                selected_target=AdapterTarget.POOLED,
                detected_dialect=None,
                top_dialects=[],
                used_fallback=True,
                did_backend=None,
            )

        if mode is RoutingMode.MANUAL:
            if manual_dialect is None:
                raise ValueError("manual_dialect must be provided when mode is MANUAL")
            target = self.specialist_map.get(manual_dialect, AdapterTarget.POOLED)
            raw_text = asr.transcribe(utterance, target)
            return TranscriptionResult(
                transcript=normalize_arabic(raw_text, mode=normalization),
                selected_target=target,
                detected_dialect=manual_dialect,
                top_dialects=[DialectScore(manual_dialect, 1.0)],
                used_fallback=(target is AdapterTarget.POOLED),
                did_backend="manual",
            )

        ranked = sorted(did.identify(utterance), key=lambda s: s.probability, reverse=True)
        top_k_scores = ranked[: self.top_k]
        top1 = top_k_scores[0] if top_k_scores else None
        detected = top1.dialect if top1 is not None else None

        if mode is RoutingMode.OTHER:
            pooled_text = normalize_arabic(
                asr.transcribe(utterance, AdapterTarget.POOLED), mode=normalization
            )
            alternatives = {
                target: normalize_arabic(asr.transcribe(utterance, target), mode=normalization)
                for target in (AdapterTarget.ZERO_SHOT_WHISPER, AdapterTarget.ZERO_SHOT_MMS)
            }
            return TranscriptionResult(
                transcript=pooled_text,
                selected_target=AdapterTarget.POOLED,
                detected_dialect=detected,
                top_dialects=top_k_scores,
                used_fallback=True,
                did_backend=did.backend_name,
                alternative_transcripts=alternatives,
            )

        # AUTO mode: enforce Confidence Gate to avoid Dialect Clash.
        if (
            top1 is not None
            and top1.probability >= self.confidence_threshold
            and top1.dialect in self.specialist_map
        ):
            target = self.specialist_map[top1.dialect]
            used_fallback = False
        else:
            target = AdapterTarget.POOLED
            used_fallback = True

        raw_text = asr.transcribe(utterance, target)
        return TranscriptionResult(
            transcript=normalize_arabic(raw_text, mode=normalization),
            selected_target=target,
            detected_dialect=detected,
            top_dialects=top_k_scores,
            used_fallback=used_fallback,
            did_backend=did.backend_name,
        )
