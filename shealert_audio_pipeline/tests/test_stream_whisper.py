"""Experiment 4 (custom/stream_whisper.py): short-window Whisper encoder, data guards, selection rule."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

torch = pytest.importorskip("torch")
whisper_model = pytest.importorskip("whisper.model")


def small_encoder():
    torch.manual_seed(0)
    return whisper_model.AudioEncoder(n_mels=80, n_ctx=1500, n_state=32, n_head=2, n_layer=2).eval()


def test_encoder_forward_equals_whisper_on_the_full_30_seconds():
    from custom.stream_whisper import encoder_forward

    enc = small_encoder()
    mel = torch.randn(2, 80, 3000)
    with torch.no_grad():
        assert torch.allclose(encoder_forward(enc, mel), enc(mel), atol=1e-5)


def test_encoder_forward_accepts_a_3_second_window_and_refuses_more_than_30():
    from custom.stream_whisper import encoder_forward

    enc = small_encoder()
    with torch.no_grad():
        assert encoder_forward(enc, torch.randn(1, 80, 300)).shape == (1, 150, 32)
        with pytest.raises(ValueError):
            encoder_forward(enc, torch.randn(1, 80, 3002))


def test_encode_short_gives_mean_and_max_of_150_frames():
    from custom.stream_whisper import encode_short

    model = SimpleNamespace(encoder=small_encoder(), dims=SimpleNamespace(n_mels=80, n_audio_state=32))
    w = np.random.default_rng(0).normal(0, 0.1, size=(3, 48000)).astype(np.float32)
    a, b = encode_short(model, list(w)), encode_short(model, list(w))
    assert a.shape == (3, 64) and np.array_equal(a, b)
    assert np.all(a[:, 32:] >= a[:, :32] - 1e-6)  # max >= mean, per dimension


def test_training_windows_refuse_test_fold_clips():
    from custom.stream_whisper import train_windows

    clips = pd.DataFrame({"fold": [1, 0]})
    with pytest.raises(AssertionError):
        train_windows(clips, None, "x", None, None, None)


def test_choice_prefers_less_data_then_larger_alpha_within_one_point():
    from custom.stream_whisper import choose

    rows = [{"data": "nb05+extra", "alpha": 100.0, "val_selection_score": 50.0},
            {"data": "nb05", "alpha": 100.0, "val_selection_score": 49.5},
            {"data": "nb05", "alpha": 10000.0, "val_selection_score": 49.2},
            {"data": "nb05", "alpha": 1000.0, "val_selection_score": 40.0}]
    assert choose(rows) == rows[2]
    assert choose(rows[:1] + rows[3:]) == rows[0]


def test_stacked_joins_yamnet_and_whisper_columns_in_order():
    from custom.stream_whisper import stacked

    s1 = {"x": np.ones((2, 3)), "w": np.zeros((2, 2)), "y": np.array([0, 2])}
    s2 = {"x": 2 * np.ones((1, 3)), "w": np.ones((1, 2)), "y": np.array([1])}
    x, y = stacked([s1, s2])
    assert x.shape == (3, 5) and list(y) == [0, 2, 1]
    assert np.array_equal(x[2], [2, 2, 2, 1, 1])
