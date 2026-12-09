"""Task 2a (YAMNet + Whisper features): pooling, cache alignment, sentence-held-out training rows."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

PHRASES = {"BCH": 0, "MAD": 0, "L01": 1, "L02": 1, "Q01": 2, "Q02": 2}
DEV_KINDS = ("clean", "aug", "noisyval_moderate", "noisyval_hard")


def _clips():
    """4 dev folds x 2 speakers x 6 phrases (none of them a frozen-test speaker)."""
    rows = []
    for fold in (1, 2, 3, 4):
        for s in range(2):
            spk = f"X{fold}{s}"
            for phrase, label in PHRASES.items():
                rows.append({"filename": f"{spk}_{phrase}.wav", "speaker_id": spk, "label": label, "fold": fold, "phrase": phrase})
    return rows


def _write_cache(folder: Path, clips, dim: int, chash: str, value, shuffle_seed=None, drop=None):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cache_config.json").write_text(json.dumps({"hash": chash}))
    for kind in DEV_KINDS:
        rows = [c for c in clips if c["filename"] != drop]
        if shuffle_seed is not None:
            rows = [rows[i] for i in np.random.default_rng(shuffle_seed).permutation(len(rows))]
        np.savez_compressed(
            folder / f"{kind}__zero.npz",
            features=np.array([value(kind, c["filename"], dim) for c in rows], np.float32),
            item_id=np.array([f"{kind}|{c['filename']}" for c in rows], dtype=object),
            params=np.array(["{}"] * len(rows), dtype=object),
            filename=np.array([c["filename"] for c in rows], dtype=object),
            speaker_id=np.array([c["speaker_id"] for c in rows], dtype=object),
            label=np.array([c["label"] for c in rows], np.int32), fold=np.array([c["fold"] for c in rows], np.int32),
            cache_config_hash=np.array(chash))


def _value(kind, filename, dim):
    rng = np.random.default_rng(abs(hash((kind, filename))) % (2 ** 32))
    return rng.normal(size=dim)


def test_pool_frames_uses_only_the_window_frames():
    from custom.whisper_extract import pool_frames

    enc = np.zeros((2, 1500, 4), np.float32)
    enc[:, :150] = np.arange(150, dtype=np.float32)[None, :, None]  # the 3 s window
    enc[:, 150:] = 1000.0  # the zero-padding frames must not leak into the features
    f = pool_frames(enc)
    assert f.shape == (2, 8)
    assert np.allclose(f[:, :4], 74.5) and np.allclose(f[:, 4:], 149.0)


def test_concat_cache_aligns_by_item_id(tmp_path):
    from custom.whisper_compare import build_concat_cache

    clips = _clips()
    _write_cache(tmp_path / "y", clips, 3, "yyyyyyyyyyyy", _value)
    _write_cache(tmp_path / "w", clips, 2, "wwwwwwwwwwww", _value, shuffle_seed=5)  # different row order
    build_concat_cache(tmp_path / "y", tmp_path / "w", tmp_path / "c")
    c = np.load(tmp_path / "c" / "clean__zero.npz", allow_pickle=True)
    y = np.load(tmp_path / "y" / "clean__zero.npz", allow_pickle=True)
    assert list(c["filename"]) == list(y["filename"])  # YAMNet order kept
    for i, fn in enumerate(c["filename"]):
        assert np.allclose(c["features"][i, :3], _value("clean", fn, 3)) and np.allclose(c["features"][i, 3:], _value("clean", fn, 2))


def test_concat_cache_refuses_different_items(tmp_path):
    from custom.whisper_compare import build_concat_cache

    clips = _clips()
    _write_cache(tmp_path / "y", clips, 3, "yyyyyyyyyyyy", _value)
    _write_cache(tmp_path / "w", clips, 2, "wwwwwwwwwwww", _value, drop=clips[0]["filename"])
    with pytest.raises(ValueError):
        build_concat_cache(tmp_path / "y", tmp_path / "w", tmp_path / "c")


def test_train_rows_equal_phase4_train_set_and_drop_held_out_sentences(tmp_path):
    from custom.experiments import Data
    from custom.whisper_compare import train_rows

    clips = _clips()
    _write_cache(tmp_path / "y", clips, 3, "yyyyyyyyyyyy", _value)
    data = Data(tmp_path / "y", "zero", None)
    for level, cw in ((0.0, "none"), (0.5, "balanced"), (1.0, "balanced")):
        x1, y1, w1 = data.train_set([1, 2, 3], level, "custom_only", cw, 1.0)
        x2, y2, w2 = train_rows(data, [1, 2, 3], level, cw)
        assert np.array_equal(x1, x2) and np.array_equal(y1, y2) and np.allclose(w1, w2)
    phrase_of = {c["filename"]: c["phrase"] for c in clips}
    x, y, _ = train_rows(data, [1, 2, 3], 1.0, "none", {"L01", "Q01"}, phrase_of)
    x_all, y_all, _ = train_rows(data, [1, 2, 3], 1.0, "none")
    assert (y == 0).sum() == (y_all == 0).sum()  # Distress phrases are never held out
    assert (y == 1).sum() == (y_all == 1).sum() // 2 and (y == 2).sum() == (y_all == 2).sum() // 2


def test_sentence_halves_partition_every_aggression_and_normal_sentence():
    from custom.whisper_compare import SENTENCE_HALVES

    a, b = SENTENCE_HALVES
    assert not (a & b)
    assert a | b == {f"{p}{i:02d}" for p in ("L", "Q") for i in range(1, 10)}


def test_sentence_heldout_predicts_every_validation_clip(tmp_path):
    from custom.experiments import EVAL_SETS, Data
    from custom.whisper_compare import sentence_heldout

    clips = _clips()
    _write_cache(tmp_path / "y", clips, 3, "yyyyyyyyyyyy", _value)
    data = Data(tmp_path / "y", "zero", None)
    phrase_of = {c["filename"]: c["phrase"] for c in clips}
    # the fake sentences L01/L02/Q01/Q02 fall in both halves, so each half leaves training data for every class
    out = sentence_heldout(data, {"level": 1.0, "cw": "balanced", "hp": 10.0}, phrase_of)
    for k in EVAL_SETS:
        assert len(out["probs"][k]) == len(out["meta"][k]) == 48 and np.allclose(out["probs"][k].sum(1), 1.0)
