"""Tests for lazy GPU adapter helpers (logit aggregation, decoding config, chunk stitching)."""

import numpy as np
import pytest

from voxarabica.asr.whisper_lora import DecodingConfig, stitch_chunk_transcripts
from voxarabica.did.models import aggregate_window_logits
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
