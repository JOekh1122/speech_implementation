"""Tests for Gradio DemoController (routing, toggles, comparison mode, and flagging)."""

from pathlib import Path

import numpy as np

from voxarabica.demo.app import DemoController
from voxarabica.demo.feedback import SilverLabelStore
from voxarabica.preprocessing.audio import PreparedUtterance
from voxarabica.preprocessing.normalize import NormalizationMode
from voxarabica.router import AdapterTarget, DialectCode, DialectScore


class FakeBackendDID:
    def __init__(self, backend_name: str, scores: list[DialectScore]) -> None:
        self.backend_name = backend_name
        self._scores = scores

    def identify(self, utterance: PreparedUtterance) -> list[DialectScore]:
        return list(self._scores)


class FakeDemoASR:
    def __init__(self) -> None:
        self.decoding = None

    def transcribe(self, utterance: PreparedUtterance, target: AdapterTarget) -> str:
        return f"عندي meeting في Cairo من {target.value}!"


def _make_controller(tmp_path: Path) -> tuple[DemoController, SilverLabelStore]:
    store = SilverLabelStore(tmp_path / "silver.jsonl")
    did_backends = {
        "Lisan v2 (20-Class)": FakeBackendDID(
            "lisan_v2", [DialectScore(DialectCode.EGY, 0.72), DialectScore(DialectCode.MSA, 0.28)]
        ),
        "mHuBERT-147 (Paper)": FakeBackendDID(
            "mhubert_147", [DialectScore(DialectCode.JOR, 0.55), DialectScore(DialectCode.EGY, 0.45)]
        ),
    }
    ctrl = DemoController(did_backends=did_backends, asr=FakeDemoASR(), feedback_store=store)
    return ctrl, store


def test_demo_controller_switches_did_backends_and_confidence_gate(tmp_path: Path):
    ctrl, store = _make_controller(tmp_path)
    pcm16 = (np.ones(16_000) * 1000).astype(np.int16)

    res_lisan = ctrl.transcribe_audio(
        (16_000, pcm16),
        did_backend_key="Lisan v2 (20-Class)",
        normalization_mode="Strict",
        confidence_threshold=0.65,
    )
    assert res_lisan.top_dialects["EGY"] == 0.72
    assert "EGY (Specialist)" in res_lisan.routing_summary
    assert res_lisan.transcript == "عندي في من"

    res_mhubert = ctrl.transcribe_audio(
        (16_000, pcm16),
        did_backend_key="mHuBERT-147 (Paper)",
        normalization_mode="Code-Switching",
        confidence_threshold=0.65,
    )
    assert "POOLED (Fallback -> Pooled)" in res_mhubert.routing_summary
    assert "meeting" in res_mhubert.transcript
    assert len(store.read_all()) == 2


def test_demo_controller_other_mode_and_flag_button(tmp_path: Path):
    ctrl, store = _make_controller(tmp_path)
    wave = np.ones(16_000, dtype=np.float32)

    res = ctrl.transcribe_audio((16_000, wave), routing_mode="Other (Compare Zero-Shot)")
    assert "Whisper (Zero-Shot)" in res.comparison_text
    assert "MMS (Zero-Shot)" in res.comparison_text

    msg = ctrl.flag_last_result()
    assert "Flagged anonymously" in msg

    entries = store.read_all()
    assert len(entries) == 2
    assert entries[0].flagged is False
    assert entries[1].flagged is True
    assert entries[1].normalization_mode is NormalizationMode.STRICT
