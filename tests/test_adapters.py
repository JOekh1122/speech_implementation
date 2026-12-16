"""Tests for lazy GPU adapter helpers (logit aggregation, decoding config, chunk stitching)."""

from pathlib import Path
import zipfile

import numpy as np
import pytest

from voxarabica.asr.train import (
    ASRLoraTrainConfig,
    build_whisper_lora_kwargs,
    cast_trainable_params_to_fp32,
    sanitize_token_ids,
    whisper_base_dtype_name,
)
from voxarabica.asr.whisper_lora import DecodingConfig, stitch_chunk_transcripts
from voxarabica.did.models import (
    aggregate_window_logits,
    prepare_model_inputs,
    resolve_did_checkpoint,
    top_score_from_logits,
)
from voxarabica.router import DialectCode


def test_aggregate_window_logits_maps_lisan_v2_and_averages_windows():
    id2label = {0: "EGY", 1: "IRA", 2: "BAH", 3: "MOR"}
    win1 = np.array([4.0, 0.0, 0.0, 0.0])
    win2 = np.array([3.0, 1.0, 0.0, 0.0])

    scores = aggregate_window_logits([win1, win2], id2label)

    assert scores[0].dialect is DialectCode.EGY
    assert any(s.dialect is DialectCode.IRQ for s in scores)
    assert any(s.dialect is DialectCode.BAH for s in scores)
    assert sum(s.probability for s in scores) == pytest.approx(1.0)


def test_aggregate_window_logits_rejects_empty_input():
    with pytest.raises(ValueError):
        aggregate_window_logits([], {0: "MSA"})


def test_decoding_config_generates_beam_and_greedy_kwargs():
    beam = DecodingConfig(strategy="beam", num_beams=5).to_generate_kwargs()
    greedy = DecodingConfig(strategy="greedy", num_beams=5).to_generate_kwargs()

    assert beam["num_beams"] == 5
    assert greedy["num_beams"] == 1
    with pytest.raises(ValueError):
        DecodingConfig(strategy="invalid").to_generate_kwargs()


def test_stitch_chunk_transcripts_deduplicates_boundary_overlap():
    chunks = [
        "مساء الخير اهلا بكم في حلقة جديدة",
        "في حلقة جديدة من برنامج بوضوح",
        "   ",
        "من برنامج بوضوح اي واحد نفسه",
    ]
    assert (
        stitch_chunk_transcripts(chunks)
        == "مساء الخير اهلا بكم في حلقة جديدة من برنامج بوضوح اي واحد نفسه"
    )


def test_build_whisper_lora_kwargs_omits_seq2seq_task_type():
    cfg = ASRLoraTrainConfig(lora_r=32, lora_alpha=64)
    kwargs = build_whisper_lora_kwargs(cfg)

    assert kwargs["r"] == 32
    assert kwargs["lora_alpha"] == 64
    assert kwargs["bias"] == "none"
    assert kwargs["target_modules"] == ["q_proj", "k_proj", "v_proj", "out_proj"]
    assert "task_type" not in kwargs


def test_sanitize_token_ids_replaces_negative_ignore_ids_and_unwraps_tuple():
    arr = sanitize_token_ids(np.array([[10, -100, -1]]), pad_token_id=50257)
    assert arr.tolist() == [[10, 50257, 50257]]

    unwrapped = sanitize_token_ids((np.array([[10, -100]]), None), pad_token_id=50257)
    assert unwrapped.tolist() == [[10, 50257]]


def test_top_score_from_logits_filters_unmapped_labels_without_msa_fallback():
    id2label = {0: "UNKNOWN_LABEL", 1: "EGY", 2: "MOR"}
    row_logits = np.array([10.0, 3.0, 1.0])

    top = top_score_from_logits(row_logits, id2label)

    assert top.dialect is DialectCode.EGY
    assert top.probability > 0.5
    with pytest.raises(ValueError):
        top_score_from_logits(np.array([1.0, 2.0]), {0: "UNKNOWN_A", 1: "UNKNOWN_B"})


def test_resolve_did_checkpoint_copies_from_nested_dir_or_zip(tmp_path: Path):
    input_root = tmp_path / "kaggle_input"
    nested = input_root / "notebooke45221c3d0" / "checkpoints" / "did_mhubert147" / "best"
    nested.mkdir(parents=True)
    (nested / "model.safetensors").write_bytes(b"weights")
    (nested / "config.json").write_text("{}", encoding="utf-8")

    target_from_dir = tmp_path / "work_dir" / "checkpoints" / "did_mhubert147" / "best"
    resolved = resolve_did_checkpoint([input_root], target_from_dir)
    assert resolved == target_from_dir
    assert (target_from_dir / "model.safetensors").read_bytes() == b"weights"

    zip_root = tmp_path / "kaggle_zip"
    zip_root.mkdir()
    zip_path = zip_root / "did_mhubert147_best.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("kaggle/working/checkpoints/did_mhubert147/best/model.safetensors", b"zipweights")
        zf.writestr("kaggle/working/checkpoints/did_mhubert147/best/config.json", "{}")

    target_from_zip = tmp_path / "work_zip" / "checkpoints" / "did_mhubert147" / "best"
    resolved_zip = resolve_did_checkpoint([zip_root], target_from_zip)
    assert resolved_zip == target_from_zip
    assert (target_from_zip / "model.safetensors").read_bytes() == b"zipweights"

    with pytest.raises(FileNotFoundError):
        resolve_did_checkpoint([tmp_path / "empty"], tmp_path / "missing" / "best")


def test_prepare_model_inputs_moves_tensors_skips_lists_and_filters_forward_kwargs():
    class _FakeTensor:
        def __init__(self, data: object) -> None:
            self.data = data
            self.device = "cpu"

        def to(self, device: str) -> "_FakeTensor":
            moved = _FakeTensor(self.data)
            moved.device = device
            return moved

    def _strict_forward(input_features, attention_mask=None):
        return input_features, attention_mask

    def _kwargs_forward(**kwargs):
        return kwargs

    raw = {
        "input_features": _FakeTensor([1.0]),
        "attention_mask": _FakeTensor([1]),
        "audio_chunk_index": [0, 1],
    }

    strict_out = prepare_model_inputs(raw, "cuda", _strict_forward)
    assert set(strict_out.keys()) == {"input_features", "attention_mask"}
    assert strict_out["input_features"].device == "cuda"
    assert strict_out["attention_mask"].device == "cuda"

    kwargs_out = prepare_model_inputs(raw, "cuda", _kwargs_forward)
    assert set(kwargs_out.keys()) == {"input_features", "attention_mask", "audio_chunk_index"}
    assert kwargs_out["audio_chunk_index"] == [0, 1]


def test_asr_lora_train_config_t4_defaults_and_cast_trainable_params_to_fp32():
    cfg = ASRLoraTrainConfig()
    assert cfg.per_device_batch_size == 2
    assert cfg.gradient_accumulation_steps == 8
    assert cfg.max_steps == 600
    assert cfg.eval_steps == 150
    assert cfg.warmup_steps == 100
    assert cfg.early_stopping_patience == 3
    assert cfg.gradient_checkpointing is True

    class _FakeData:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.float_calls = 0

        def float(self) -> "_FakeData":
            self.float_calls += 1
            return _FakeData(f"{self.tag}_fp32")

    class _FakeParam:
        def __init__(self, requires_grad: bool, tag: str) -> None:
            self.requires_grad = requires_grad
            self.data = _FakeData(tag)

    class _FakeModel:
        def __init__(self) -> None:
            self._params = [
                _FakeParam(False, "frozen"),
                _FakeParam(True, "lora_a"),
                _FakeParam(True, "lora_b"),
            ]

        def parameters(self):
            return self._params

    fake = _FakeModel()
    cast_count = cast_trainable_params_to_fp32(fake)

    assert cast_count == 2
    assert fake._params[0].data.tag == "frozen"
    assert fake._params[0].data.float_calls == 0
    assert fake._params[1].data.tag == "lora_a_fp32"
    assert fake._params[2].data.tag == "lora_b_fp32"


def test_whisper_base_dtype_stays_fp32_on_cuda_for_generate_eval_compatibility():
    assert whisper_base_dtype_name(use_cuda=True) == "float32"
    assert whisper_base_dtype_name(use_cuda=False) == "float32"
