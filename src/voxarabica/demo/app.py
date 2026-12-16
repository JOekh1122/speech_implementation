"""Gradio live demo UI and testable DemoController for VoxArabica++."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time
from typing import Any, Mapping

import numpy as np

from voxarabica.asr.whisper_lora import DecodingConfig
from voxarabica.demo.feedback import FeedbackEntry, SilverLabelStore
from voxarabica.preprocessing.audio import VoiceActivityDetector, prepare_utterance
from voxarabica.preprocessing.normalize import NormalizationMode
from voxarabica.router import (
    AdapterTarget,
    DialectCode,
    DialectIdentifier,
    DialectRouter,
    RoutingMode,
    SpeechRecognizer,
)

ROUTING_MODE_MAP: dict[str, RoutingMode] = {
    "Auto (Confidence-Gated)": RoutingMode.AUTO,
    "Manual": RoutingMode.MANUAL,
    "Other (Compare Zero-Shot)": RoutingMode.OTHER,
}

NORM_MODE_MAP: dict[str, NormalizationMode] = {
    "Strict": NormalizationMode.STRICT,
    "Code-Switching": NormalizationMode.CODE_SWITCHING,
}


def _to_float32_audio(waveform: np.ndarray) -> np.ndarray:
    arr = np.asarray(waveform)
    if np.issubdtype(arr.dtype, np.integer):
        max_val = float(np.iinfo(arr.dtype).max)
        return (arr.astype(np.float32) / max_val) if max_val > 0 else arr.astype(np.float32)
    return arr.astype(np.float32)


@dataclass(frozen=True)
class DemoResponse:
    """Structured output rendered by the Gradio dual-panel UI."""

    top_dialects: dict[str, float]
    transcript: str
    routing_summary: str
    comparison_text: str


class DemoController:
    """Pure controller orchestrating VAD, Dual-DID, Router, LoRA ASR, and Silver Labels."""

    def __init__(
        self,
        *,
        did_backends: Mapping[str, DialectIdentifier],
        asr: SpeechRecognizer,
        feedback_store: SilverLabelStore,
        vad: VoiceActivityDetector | None = None,
    ) -> None:
        if not did_backends:
            raise ValueError("At least one DID backend must be provided")
        self.did_backends = dict(did_backends)
        self.asr = asr
        self.feedback_store = feedback_store
        self.vad = vad
        self._last_entry: FeedbackEntry | None = None

    def transcribe_audio(
        self,
        audio_input: tuple[int, np.ndarray] | None,
        *,
        routing_mode: str = "Auto (Confidence-Gated)",
        manual_dialect: str = "MSA",
        did_backend_key: str | None = None,
        normalization_mode: str = "Strict",
        decoding_strategy: str = "Beam Search (5)",
        confidence_threshold: float = 0.65,
    ) -> DemoResponse:
        """Process uploaded or microphone audio and return Top-5 DID + ASR output."""
        if audio_input is None:
            return DemoResponse(
                top_dialects={},
                transcript="",
                routing_summary="No audio provided. Record or upload a .wav/.mp3/.flac file.",
                comparison_text="",
            )

        sample_rate, raw_wave = audio_input
        float_wave = _to_float32_audio(raw_wave)
        prepared = prepare_utterance(float_wave, int(sample_rate), vad=self.vad)

        if not prepared.is_speech:
            self._last_entry = None
            return DemoResponse(
                top_dialects={},
                transcript="",
                routing_summary="No speech detected (silence trimmed by VAD).",
                comparison_text="",
            )

        if hasattr(self.asr, "decoding"):
            strategy = "beam" if "Beam" in decoding_strategy else "greedy"
            self.asr.decoding = DecodingConfig(strategy=strategy)  # type: ignore[attr-defined]

        backend_key = did_backend_key or next(iter(self.did_backends.keys()))
        if backend_key not in self.did_backends:
            raise ValueError(f"Unknown DID backend: {backend_key!r}")
        did = self.did_backends[backend_key]

        mode = ROUTING_MODE_MAP[routing_mode]
        norm = NORM_MODE_MAP[normalization_mode]
        manual_code = DialectCode(manual_dialect) if mode is RoutingMode.MANUAL else None

        t0 = time.perf_counter()
        router = DialectRouter(confidence_threshold=confidence_threshold)
        res = router.route(
            prepared,
            did=did,
            asr=self.asr,
            mode=mode,
            manual_dialect=manual_code,
            normalization=norm,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        top_dialects = {s.dialect.value: round(float(s.probability), 4) for s in res.top_dialects}
        fallback_tag = "Fallback -> Pooled" if res.used_fallback else "Specialist"
        summary = (
            f"DID: {res.did_backend or backend_key} | "
            f"Target: {res.selected_target.value.upper()} ({fallback_tag}) | "
            f"Norm: {norm.value} | Latency: {latency_ms:.0f} ms"
        )

        comp_lines: list[str] = []
        for target, alt_text in res.alternative_transcripts.items():
            label = (
                "Whisper (Zero-Shot)"
                if target is AdapterTarget.ZERO_SHOT_WHISPER
                else "MMS (Zero-Shot)"
            )
            comp_lines.append(f"{label}:\n{alt_text}")
        comparison_text = "\n\n".join(comp_lines)

        audio_hash = hashlib.sha256(prepared.waveform.tobytes()).hexdigest()[:16]
        entry = FeedbackEntry(
            transcript=res.transcript,
            selected_target=res.selected_target,
            top_dialects=res.top_dialects,
            did_backend=res.did_backend or backend_key,
            normalization_mode=norm,
            flagged=False,
            duration_sec=prepared.duration_sec,
            audio_sha256=audio_hash,
        )
        self._last_entry = entry
        self.feedback_store.record(entry)

        return DemoResponse(
            top_dialects=top_dialects,
            transcript=res.transcript,
            routing_summary=summary,
            comparison_text=comparison_text,
        )

    def flag_last_result(self) -> str:
        """Record an anonymous user flag for the latest transcription."""
        if self._last_entry is None:
            return "Nothing to flag yet — transcribe an utterance first."
        flagged_entry = FeedbackEntry(
            transcript=self._last_entry.transcript,
            selected_target=self._last_entry.selected_target,
            top_dialects=self._last_entry.top_dialects,
            did_backend=self._last_entry.did_backend,
            normalization_mode=self._last_entry.normalization_mode,
            flagged=True,
            duration_sec=self._last_entry.duration_sec,
            audio_sha256=self._last_entry.audio_sha256,
        )
        self.feedback_store.record(flagged_entry)
        return "Flagged anonymously for Silver Label filtering (no personal metadata stored)."


def build_gradio_app(controller: DemoController) -> Any:
    """Build the dual-panel VoxArabica++ Gradio web application."""
    import gradio as gr

    backend_choices = list(controller.did_backends.keys())

    def _on_submit(
        audio: tuple[int, np.ndarray] | None,
        routing_mode: str,
        manual_dialect: str,
        did_backend: str,
        norm_mode: str,
        decoding: str,
        threshold: float,
    ) -> tuple[dict[str, float], str, str, str]:
        resp = controller.transcribe_audio(
            audio,
            routing_mode=routing_mode,
            manual_dialect=manual_dialect,
            did_backend_key=did_backend,
            normalization_mode=norm_mode,
            decoding_strategy=decoding,
            confidence_threshold=threshold,
        )
        return resp.top_dialects, resp.transcript, resp.routing_summary, resp.comparison_text

    with gr.Blocks(title="VoxArabica++ — Dialect-Aware Arabic ASR") as demo:
        gr.Markdown(
            "# VoxArabica++ — Dialect-Aware Arabic ASR\n"
            "Swappable **Dual-DID** (`Lisan v2` vs. `mHuBERT-147` Freeze-and-Thaw) "
            "→ **Confidence-Gated Router** → **Shared Whisper + LoRA Adapters**."
        )
        with gr.Row():
            with gr.Column(scale=1):
                audio_in = gr.Audio(
                    sources=["microphone", "upload"],
                    type="numpy",
                    label="Utterance (.wav / .mp3 / .flac or Microphone)",
                )
                routing_radio = gr.Radio(
                    choices=list(ROUTING_MODE_MAP.keys()),
                    value="Auto (Confidence-Gated)",
                    label="Routing Mode",
                )
                manual_dd = gr.Dropdown(
                    choices=["MSA", "EGY", "MOR", "KSA"],
                    value="MSA",
                    label="Manual Dialect Override (used in Manual mode)",
                )
                did_radio = gr.Radio(
                    choices=backend_choices,
                    value=backend_choices[0],
                    label="DID Backend",
                )
                with gr.Row():
                    norm_radio = gr.Radio(
                        choices=list(NORM_MODE_MAP.keys()),
                        value="Strict",
                        label="Normalization Policy",
                    )
                    decode_radio = gr.Radio(
                        choices=["Beam Search (5)", "Greedy"],
                        value="Beam Search (5)",
                        label="Decoding",
                    )
                gate_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    step=0.05,
                    value=0.65,
                    label="Confidence Gate Threshold (τ)",
                )
                submit_btn = gr.Button("Transcribe", variant="primary")

            with gr.Column(scale=1):
                dialect_lbl = gr.Label(num_top_classes=5, label="Top-5 Predicted Dialects")
                transcript_box = gr.Textbox(
                    label="Transcription",
                    lines=4,
                    rtl=True,
                )
                route_box = gr.Textbox(label="Routing & Latency", interactive=False)
                comp_box = gr.Textbox(
                    label="Zero-Shot Comparison (Other Mode)",
                    lines=4,
                    rtl=True,
                )
                flag_btn = gr.Button("Flag Incorrect Output (Anonymous Silver Label)")
                flag_status = gr.Markdown("")

        submit_btn.click(
            fn=_on_submit,
            inputs=[
                audio_in,
                routing_radio,
                manual_dd,
                did_radio,
                norm_radio,
                decode_radio,
                gate_slider,
            ],
            outputs=[dialect_lbl, transcript_box, route_box, comp_box],
        )
        flag_btn.click(fn=controller.flag_last_result, inputs=[], outputs=[flag_status])

    return demo
