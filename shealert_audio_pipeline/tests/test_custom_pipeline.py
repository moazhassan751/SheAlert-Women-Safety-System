"""Tests for the custom-data pipeline, the shared preprocessing contract and the review fixes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

CUSTOM_ROOT = PIPELINE_ROOT.parent / "audio data set fyp" / "custom dataset" / "dataset_fyp"
NOISE_DIR = PIPELINE_ROOT.parent / "kaggle_custom" / "package" / "noise_pool"
RIDGE_TFLITE = PIPELINE_ROOT / "output" / "models" / "shealert_verified_ridge_fp16.tflite"
KOTLIN_DIR = PIPELINE_ROOT / "android_handover" / "kotlin"

needs_custom = pytest.mark.skipif(not (CUSTOM_ROOT / "dataset_splits.csv").exists(), reason="custom dataset not present")


# --------------------------------------------------------------------------- frozen test fold
@needs_custom
def test_frozen_test_fold_identity_and_no_test_speaker_in_train_or_val():
    from custom.custom_data import TEST_SPEAKERS, dev_rotations, load_custom_splits

    df = load_custom_splits(CUSTOM_ROOT, verify=True)  # raises on SHA / speaker-set change
    assert len(df[df["fold"] == 0]) == 255
    for rot in dev_rotations(df):
        for part in (rot["train"], rot["val"]):
            assert not set(part["speaker_id"]) & set(TEST_SPEAKERS)
            assert (part["fold"] != 0).all()
        assert not set(rot["train"]["speaker_id"]) & set(rot["val"]["speaker_id"])


@needs_custom
def test_leak_guard_rejects_a_test_speaker():
    from custom.custom_data import FrozenSplitError, assert_no_test_leak, load_custom_splits

    df = load_custom_splits(CUSTOM_ROOT, verify=True)
    with pytest.raises(FrozenSplitError):
        assert_no_test_leak(df[df["fold"] == 0].head(1))


def test_split_sha_mismatch_is_refused(tmp_path):
    from custom.custom_data import FrozenSplitError, load_custom_splits

    (tmp_path / "dataset_splits.csv").write_text("filename,filepath,speaker_id,gender,class,fold,split\n")
    (tmp_path / "dataset_manifest.csv").write_text("filename\n")
    with pytest.raises(FrozenSplitError):
        load_custom_splits(tmp_path, verify=True)


# --------------------------------------------------------------------------- augmentation v2
def _dev_frame(n=200):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"filename": [f"c{i}.wav" for i in range(n)], "path": "", "speaker_id": [f"S{i % 20}" for i in range(n)],
                         "class": rng.choice(["Distress", "Aggression", "Normal"], n), "label": 0, "fold": [1 + (i % 20) % 4 for i in range(n)]})


def test_augmentation_levels_are_nested_and_respect_rotation():
    from custom import augment_v2 as A

    dev = _dev_frame()
    plan = A.plan_copies(dev)
    sets = {lv: set(A.copies_for_training(plan, [1, 2, 3], lv)["copy_id"]) for lv in A.LEVELS}
    assert sets[0.0] == set()
    assert sets[0.2] <= sets[0.3] <= sets[0.5] <= sets[1.0]
    assert len(sets[1.0]) == (dev["fold"] != 4).sum()  # 100 % = one copy per training clip
    assert (A.copies_for_training(plan, [1, 2, 3], 1.0)["fold"] != 4).all()  # validation speakers never augmented


def test_augmentation_plan_refuses_test_fold():
    from custom import augment_v2 as A

    dev = _dev_frame(); dev.loc[0, "fold"] = 0
    with pytest.raises(ValueError):
        A.plan_copies(dev)


def test_augment_output_is_finite_same_length_and_changed():
    from custom import augment_v2 as A

    rng = np.random.default_rng(1)
    y = (0.3 * np.sin(2 * np.pi * 220 * np.arange(32000) / 16000)).astype(np.float32)
    noise = [rng.normal(0, 0.1, 40000).astype(np.float32)]
    for seed in range(20):
        out, params = A.augment(y, noise, np.random.default_rng(seed))
        assert out.shape == y.shape and np.all(np.isfinite(out)) and params
        assert not np.allclose(out, y)


def test_add_noise_hits_requested_snr_against_active_speech():
    from custom import augment_v2 as A

    rng = np.random.default_rng(2)
    y = np.concatenate([np.zeros(8000), 0.5 * rng.standard_normal(16000)]).astype(np.float32)
    noise = rng.standard_normal(30000).astype(np.float32)
    out = A.add_noise(y, noise, 10.0, rng)
    added = out - y
    snr = 20 * np.log10(A.active_rms(y) / np.sqrt(np.mean(added ** 2)))
    assert abs(snr - 10.0) < 0.1


# --------------------------------------------------------------------------- noise handling
def test_noise_is_resampled_to_16k(tmp_path):
    import soundfile as sf

    from custom.preprocessing import load_audio

    sr = 44100
    tone = np.sin(2 * np.pi * 1000 * np.arange(sr) / sr).astype(np.float32)  # 1 s at 44.1 kHz
    sf.write(tmp_path / "n.wav", tone, sr)
    y = load_audio(tmp_path / "n.wav")
    assert abs(len(y) - 16000) <= 1
    peak_hz = np.argmax(np.abs(np.fft.rfft(y))) * 16000 / len(y)
    assert abs(peak_hz - 1000) < 5  # still a 1 kHz tone after resampling


def test_legacy_e3_noise_loader_resamples(tmp_path):
    import soundfile as sf

    import cache_augmented_embeddings as cae

    sf.write(tmp_path / "n.wav", np.zeros(44100, np.float32) + 0.1, 44100)
    assert abs(len(cae.load_noise_16k(tmp_path / "n.wav")) - 16000) <= 1


@pytest.mark.skipif(not (NOISE_DIR / "noise_manifest.csv").exists(), reason="noise pool not built")
def test_noise_pool_split_by_file_and_16k():
    import soundfile as sf

    from custom.noise_pool import check_pool_separation

    m = pd.read_csv(NOISE_DIR / "noise_manifest.csv")
    check_pool_separation(m)
    assert set(m["pool"]) == {"train", "val", "test"}
    for f in m.groupby("pool").head(3)["file"]:
        info = sf.info(NOISE_DIR / f)
        assert info.samplerate == 16000 and info.channels == 1
    public = pd.read_csv(PIPELINE_ROOT / "output" / "splits.csv")["filepath"].str.replace("\\", "/")
    assert not m[m["pool"] != "train"]["source_rel"].isin(set(public)).any()


# --------------------------------------------------------------------------- weights
def test_class_balanced_weights_have_mean_one_and_equal_class_mass():
    from custom.heads import class_balanced_weights

    y = np.array([0] * 10 + [1] * 30 + [2] * 60)
    w = class_balanced_weights(y)
    assert abs(w.mean() - 1.0) < 1e-12
    assert np.allclose([w[y == c].sum() for c in range(3)], w.sum() / 3)


def test_e5_source_weights_are_normalised():
    from run_stage1_experiments_e2e5 import source_balanced_weights

    sources = np.array(["semour"] * 900 + ["cremad"] * 90 + ["ravdess"] * 10)
    w = source_balanced_weights(sources)
    assert abs(float(w.mean()) - 1.0) < 1e-5  # was 0.006 before the fix
    assert np.allclose([w[sources == s].sum() for s in ("semour", "cremad", "ravdess")], len(sources) / 3, rtol=1e-4)


# --------------------------------------------------------------------------- ridge
def test_fast_ridge_equals_sklearn_ridgeclassifier_with_weights():
    from sklearn.linear_model import RidgeClassifier
    from sklearn.preprocessing import StandardScaler

    from custom.heads import FastRidgePath

    rng = np.random.default_rng(0)
    x, y, w = rng.normal(size=(500, 30)), rng.integers(0, 3, 500), rng.uniform(0.2, 3, 500)
    path = FastRidgePath(x, y, w)
    s = StandardScaler().fit(x)
    for alpha in (0.1, 10.0, 1000.0):
        ref = RidgeClassifier(alpha=alpha).fit(s.transform(x), y, sample_weight=w).decision_function(s.transform(x))
        assert np.max(np.abs(path.model(alpha).decision(x) - ref)) < 1e-8


def test_ridge_dense_folding_matches_decision_function():
    from sklearn.linear_model import RidgeClassifier
    from sklearn.preprocessing import StandardScaler

    from custom.heads import FastRidgePath
    from export_verified_ridge_head import fold_scaler_ridge

    rng = np.random.default_rng(3)
    x, y = rng.normal(2.0, 3.0, size=(400, 64)), rng.integers(0, 3, 400)
    scaler = StandardScaler().fit(x)
    clf = RidgeClassifier(alpha=1.0).fit(scaler.transform(x), y)
    *_, kernel, bias = fold_scaler_ridge(scaler, clf)
    ref = clf.decision_function(scaler.transform(x))
    assert np.max(np.abs(x @ kernel + bias - ref)) < 1e-3  # float32 folding
    m = FastRidgePath(x, y).model(1.0)
    k2, b2 = m.folded_dense()
    assert np.max(np.abs(x @ k2 + b2 - m.decision(x))) < 1e-8


# --------------------------------------------------------------------------- shared thresholds
def test_threshold_at_far_is_exact_under_ties_and_matches_bruteforce():
    from experiment_protocol import threshold_at_far

    rng = np.random.default_rng(5)
    labels = rng.integers(0, 3, 600)
    probs = np.round(rng.uniform(size=600), 2)  # many ties
    for far in (0.01, 0.05, 0.1, 0.2):
        th, rec = threshold_at_far(probs, labels, far)
        assert np.mean(probs[labels == 2] >= th) <= far + 1e-12
        best = (1.0, -1.0)
        for c in np.unique(np.concatenate(([0.0], probs, [1.0]))):  # the original loop semantics
            a = probs >= c
            if np.mean(a[labels == 2]) <= far and np.mean(a[labels == 0]) > best[1]:
                best = (float(c), float(np.mean(a[labels == 0])))
        assert (th, rec) == pytest.approx(best)


def test_apply_temperature_identity_and_sharpening():
    from experiment_protocol import apply_temperature

    p = np.array([[0.6, 0.3, 0.1]])
    assert np.allclose(apply_temperature(p, 1.0), p)
    assert apply_temperature(p, 0.5)[0, 0] > 0.6


# --------------------------------------------------------------------------- preprocessing contract
def test_window_contract_crop_pad_and_peak_norm():
    from custom.preprocessing import WINDOW_SAMPLES, make_window

    rng = np.random.default_rng(0)
    long = rng.normal(0, 0.1, 80000).astype(np.float32)
    w = make_window(long)
    assert len(w) == WINDOW_SAMPLES and abs(np.max(np.abs(w)) - 1.0) < 1e-6
    centre = long[16000:64000]
    assert np.allclose(w, centre / np.max(np.abs(centre)))  # per-WINDOW normalisation (phone rule)
    short = rng.normal(0, 0.1, 20000).astype(np.float32)
    assert len(make_window(short, pad="zero")) == WINDOW_SAMPLES
    assert len(make_window(short, pad="native")) == 20000
    with pytest.raises(ValueError):
        make_window(short, pad="noise")
    assert len(make_window(short, pad="noise", noise=rng.normal(0, 1, 5000).astype(np.float32))) == WINDOW_SAMPLES
    silent = np.zeros(48000, np.float32)
    assert np.all(make_window(silent) == 0)  # below 1e-6 peak: untouched, like Kotlin


def test_preprocessing_parity_with_kotlin_rule():
    """Python make_window == Kotlin classifyWindow normalisation for any full 48,000-sample window."""
    from custom.preprocessing import make_window

    rng = np.random.default_rng(9)
    for scale in (1e-7, 1e-3, 0.5, 3.0):
        x = (rng.normal(0, 1, 48000) * scale).astype(np.float32)
        max_amp = float(np.max(np.abs(x)))
        norm = np.float32(1.0 / max_amp) if max_amp > 1e-6 else np.float32(1.0)  # Kotlin: samples[i] * normFactor
        kotlin = (x * norm).astype(np.float32)
        assert np.allclose(make_window(x), kotlin, rtol=1e-6, atol=1e-7)


# --------------------------------------------------------------------------- Android
@pytest.mark.skipif(not RIDGE_TFLITE.exists(), reason="shipped TFLite asset not present")
def test_real_tflite_asset_io_shapes_match_kotlin_buffers():
    import tensorflow as tf

    interp = tf.lite.Interpreter(model_path=str(RIDGE_TFLITE))
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    assert inp["shape"].tolist() == [48000]
    assert int(np.prod(out["shape"])) == 3  # Kotlin reads 3 floats from a flat buffer
    interp.set_tensor(inp["index"], np.zeros(48000, np.float32) + 0.01)
    interp.invoke()
    probs = interp.get_tensor(out["index"]).reshape(-1)
    assert probs.shape == (3,) and abs(float(probs.sum()) - 1.0) < 1e-2


def test_kotlin_reads_flat_output_not_batch_array():
    src = (KOTLIN_DIR / "SheAlertAudioClassifier.kt").read_text(encoding="utf-8")
    assert "Array(1) { FloatArray(NUM_CLASSES) }" not in src
    assert "getOutputTensor(0)" in src and "numElements()" in src


def test_kotlin_tier2_matches_python_rules_on_synthetic_signals():
    sys.path.insert(0, str(PIPELINE_ROOT / "analysis"))
    from tier2_kotlin_parity import decide, kotlin_new_pitch, kotlin_new_rms, kotlin_new_zcr

    from cascade.tier2_rules import Tier2RuleFilter

    ref, rng = Tier2RuleFilter(), np.random.default_rng(4)
    t = np.arange(48000) / 16000
    signals = [0.3 * np.sin(2 * np.pi * f * t) + rng.normal(0, a, 48000) for f in (120, 250, 450, 900) for a in (0.0, 0.05, 0.3)]
    signals += [rng.normal(0, s, 48000) for s in (0.001, 0.05, 0.5)]
    for s in signals:
        s = s.astype(np.float32)
        r = ref.evaluate(s)
        assert kotlin_new_pitch(s) == pytest.approx(r.pitch_hz, abs=1e-6)
        assert kotlin_new_zcr(s) == pytest.approx(r.zcr_value, abs=1e-12)
        assert kotlin_new_rms(s) == pytest.approx(r.rms_value, rel=1e-9)
        assert decide(kotlin_new_rms(s), kotlin_new_pitch(s), kotlin_new_zcr(s)) == r.passed
    kt = (KOTLIN_DIR / "AudioCascadeManager.kt").read_text(encoding="utf-8")
    assert "rmsInt16 > rmsThresholdInt16" in kt and ">= rmsThresholdInt16" not in kt


# --------------------------------------------------------------------------- provenance
def test_cache_reader_refuses_foreign_config_hash(tmp_path):
    from provenance import CacheIdentityError, load_cached_npz

    np.savez(tmp_path / "x.npz", features=np.zeros((1, 2)), cache_config_hash=np.array("aaaaaaaaaaaa"))
    load_cached_npz(tmp_path / "x.npz", expected_hash="aaaaaaaaaaaa")
    with pytest.raises(CacheIdentityError):
        load_cached_npz(tmp_path / "x.npz", expected_hash="bbbbbbbbbbbb")


def test_pinned_official_cache_matches_registry():
    from provenance import CACHE_REGISTRY, load_cached_npz

    npz = PIPELINE_ROOT / "output" / "cached_embeddings" / "center_3s" / "fold_ood.npz"
    if not (CACHE_REGISTRY.exists() and npz.exists()):
        pytest.skip("official cache or registry absent")
    load_cached_npz(npz)  # raises if the frozen cache was modified


def test_stream_alerts_refractory_and_event_scoring():
    """k-of-n + refractory alerting, event hit window, false alarms and Poisson CI (stream_sim)."""
    import pandas as pd

    from custom.stream_sim import alerts_from, evaluate_alerts, poisson_ci

    ends = np.arange(1, 31, dtype=float) + 3.0  # 30 windows, hop 1 s, 3 s long
    p = np.zeros(30); p[[4, 5, 6, 20]] = 0.9  # a 3-window burst, then one isolated hit
    sc = pd.DataFrame({"end_s": ends, "p_distress": p})
    assert alerts_from(sc, 0.5, k=2, n=2) == [9.0]  # 2-of-2 fires once; refractory suppresses the 3rd window
    assert alerts_from(sc, 0.5, k=1, n=1) == [8.0, 24.0]
    events = [{"start_s": 5.0, "end_s": 7.0, "label": 0}, {"start_s": 15.0, "end_s": 17.0, "label": 2}]
    r = evaluate_alerts([9.0, 24.0], events, hours=1.0)
    assert r["distress_events"] == 1 and r["distress_event_recall_pct"] == 100.0 and r["false_alarms"] == 1
    assert evaluate_alerts([], [events[1]], hours=1.0)["distress_event_recall_pct"] is None  # no Distress -> undefined, not 0
    lo, hi = poisson_ci(0)
    assert lo == 0.0 and 3.6 < hi < 3.8  # exact 95 % upper bound for 0 events is 3.689


def _evaluate_alerts_reference(alerts, events, tol_s=1.5):
    """The original (pre-2026-12-06) per-alert loops of stream_sim.evaluate_alerts."""
    distress = [e for e in events if e["label"] == 0]
    hit = [any(e["start_s"] <= a <= e["end_s"] + 3.0 + tol_s for a in alerts) for e in distress]
    false = [a for a in alerts if not any(e["label"] == 0 and e["start_s"] <= a <= e["end_s"] + 3.0 + tol_s for e in events)]
    return len(distress), (round(100 * float(np.mean(hit)), 1) if hit else None), len(false)


def test_vectorised_evaluate_alerts_equals_original_loops():
    from custom.stream_sim import evaluate_alerts

    rng = np.random.default_rng(7)
    for trial in range(300):
        events, t = [], float(rng.uniform(0, 5))
        for _ in range(int(rng.integers(0, 25))):
            d = float(rng.uniform(0.5, 4.0))
            events.append({"start_s": t, "end_s": t + d, "label": int(rng.integers(0, 3))})
            t += d + float(rng.uniform(0.0, 12.0))  # gaps shorter than the 4.5 s tolerance -> overlapping spans too
        alerts = sorted(rng.uniform(0, t + 10, int(rng.integers(0, 60))).round(1))  # rounding -> boundary ties
        if trial % 3 == 0 and events:  # alerts exactly on span boundaries
            alerts = sorted(alerts + [events[0]["start_s"], events[-1]["end_s"] + 4.5])
        r = evaluate_alerts(alerts, events, hours=1.0)
        assert (r["distress_events"], r["distress_event_recall_pct"], r["false_alarms"]) == _evaluate_alerts_reference(alerts, events)


def test_dense_threshold_grid_reaches_one_false_alarm_per_hour():
    """The old grid stopped at the 99.9th percentile of window scores; <= 1 FA/h needs ~1 false window in 10,000."""
    import pandas as pd

    from custom.stream_sim import fit_operating_point

    ends = 3.0 + 0.5 * np.arange(7200)  # one hour of windows at hop 0.5 s
    p = np.random.default_rng(3).permutation(np.linspace(0.0, 0.85, 7200))  # background, all <= 0.85
    events = [{"start_s": 1800.0, "end_s": 1802.0, "label": 0}]
    p[np.isin(ends, [1801.0, 1801.5])] = 0.99  # the Distress event: two windows at 0.99
    p[np.isin(ends, [600.0, 600.5, 3000.0, 3000.5])] = 0.97  # two background bursts just below it
    scored = [(pd.DataFrame({"end_s": ends, "p_distress": p}), events, 1.0)]
    old = fit_operating_point(scored, budget=1.0, dense_top=False)
    new = fit_operating_point(scored, budget=1.0)
    # old grid tops out at the 99.9th percentile (~0.85): both bursts fire there (>= 2 FA/h, even 2-of-n),
    # so only operating points that never fire meet the budget
    assert old["val_recall"] == 0.0
    assert new["val_recall"] == 1.0 and new["val_fa_per_hour"] == 0.0 and 0.97 < new["threshold"] <= 0.99


def test_rerecord_clip_class_is_not_taken_from_the_most_distress_like_window():
    from custom.rerecord_score import clip_decision

    windows = [[0.6, 0.1, 0.3], [0.1, 0.1, 0.8], [0.1, 0.1, 0.8]]  # one Distress-like window in a Normal recording
    pred, p_max = clip_decision(windows)
    assert pred == 2 and p_max == 0.6  # class from the mean (Normal); the alert still sees the 0.6 window
    assert clip_decision([]) == (2, 0.0)  # nothing passed the gates -> Normal, no alert


def test_kaggle_package_lists_every_module_the_scripts_import():
    """Regression: Kaggle notebook 03 failed with 'No module named cascade.noise_reduction' because
    build_package.py shipped only part of the cascade package that cascade/__init__.py imports."""
    import importlib.util

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("build_package", root / "kaggle_custom" / "build_package.py")
    bp = importlib.util.module_from_spec(spec); spec.loader.exec_module(bp)
    listed = set(bp.CODE_FILES)
    pipeline = root / "shealert_audio_pipeline"
    for pkg in ("cascade", "custom", "models"):
        for f in (pipeline / pkg).glob("*.py"):
            assert f"{pkg}/{f.name}" in listed, f"{pkg}/{f.name} is not shipped to Kaggle"


def test_hard_negative_windows_shape_level_and_determinism():
    from custom.hard_negatives import LEVEL_DBFS, WIN, negative_windows

    rng = np.random.default_rng(0)
    pool = [rng.normal(size=20000).astype(np.float32), rng.normal(size=70000).astype(np.float32)]  # one shorter than a window
    a, b = negative_windows(pool, 12, seed=7), negative_windows(pool, 12, seed=7)
    assert a.shape == (12, WIN) and np.array_equal(a, b)  # deterministic per seed
    rms_db = 20 * np.log10(np.sqrt(np.mean(a.astype(np.float64) ** 2, axis=1)))
    assert rms_db.max() <= LEVEL_DBFS[1] + 0.5  # band-limiting only removes energy
    assert rms_db.min() >= LEVEL_DBFS[0] - 12.0


def test_hard_negatives_are_normal_and_leave_real_weights_unchanged():
    import custom.hard_negatives as H

    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, 8)); y = np.repeat([0, 1, 2], 20); w = np.linspace(0.5, 1.5, 60)

    class FakeData:
        def train_set(self, folds, level, regime, cw, pub_weight):
            return x, y, w

    captured = {}

    class FakeRidge:
        def __init__(self, xx, yy, ww):
            captured.update(x=xx, y=yy, w=ww)

        def model(self, alpha):
            return alpha

    import custom.heads
    orig = custom.heads.FastRidgePath
    custom.heads.FastRidgePath = FakeRidge
    try:
        H.train_head(FakeData(), [1, 2, 3], rng.normal(size=(15, 8)))
    finally:
        custom.heads.FastRidgePath = orig
    assert len(captured["y"]) == 75 and (captured["y"][60:] == 2).all()
    ww = captured["w"]; assert abs(ww.mean() - 1.0) < 1e-9
    ratio = ww[:60] / w  # real samples keep their relative weights (one common rescale only)
    assert np.allclose(ratio, ratio[0])
    assert np.allclose(ww[60:] / ratio[0], w[y == 2].mean())  # each negative weighs like an average Normal sample


def test_window_content_labels_by_majority_overlap():
    import pandas as pd

    from custom.hard_negatives import window_content

    frame = pd.DataFrame({"t_s": [0.0, 2.0, 10.0], "end_s": [3.0, 5.0, 13.0]})
    events = [{"start_s": 1.0, "end_s": 4.0, "label": 0}]
    assert window_content(frame, events) == ["Distress", "Distress", "noise_only"]  # 2/3 and 2/3 overlap; none
    assert window_content(frame.iloc[:1], [{"start_s": 2.5, "end_s": 4.0, "label": 1}]) == ["noise_only"]  # 1/6 overlap


def test_stream_training_window_labels():
    import pandas as pd

    from custom.stream_training import train_window_labels

    frame = pd.DataFrame({"t_s": [0.0, 4.0, 6.0, 20.0], "end_s": [3.0, 7.0, 9.0, 23.0]})
    events = [{"start_s": 5.0, "end_s": 7.5, "label": 0},   # 2.5 s Distress phrase
              {"start_s": 8.5, "end_s": 9.5, "label": 1}]   # 1.0 s Aggression phrase
    lab = train_window_labels(frame, events)
    assert lab[0] == 2           # background only -> Normal
    assert lab[1] == 0           # 2.0 s of the Distress phrase (>= 1.5 s) -> Distress
    assert lab[2] == 0           # 1.5 s of Distress beats 0.5 s of Aggression -> Distress
    assert lab[3] == 2
    short = train_window_labels(pd.DataFrame({"t_s": [8.0], "end_s": [11.0]}), [{"start_s": 8.2, "end_s": 9.2, "label": 1}])
    assert short[0] == 1         # a whole 1.0 s phrase inside the window counts (>= 80 % of the event)
    partial = train_window_labels(pd.DataFrame({"t_s": [0.0], "end_s": [3.0]}), [{"start_s": 2.0, "end_s": 6.0, "label": 0}])
    assert partial[0] == -1      # 1.0 s of a 4 s phrase is ambiguous -> dropped, never taught as Normal


def test_stream_training_selection_prefers_simpler_within_tolerance():
    from custom.stream_training import choose

    rows = [{"key": "clips|a1000", "regime": "clips", "alpha": 1000.0, "val_selection_score": 4.0},
            {"key": "stream|a100", "regime": "stream", "alpha": 100.0, "val_selection_score": 20.0},
            {"key": "stream|a10000", "regime": "stream", "alpha": 10000.0, "val_selection_score": 19.5},
            {"key": "clips+stream|a1000", "regime": "clips+stream", "alpha": 1000.0, "val_selection_score": 20.4}]
    assert choose(rows)["key"] == "stream|a10000"  # within 1 point of the best: simpler regime, then larger alpha
    assert choose(rows, tol=0.0)["key"] == "clips+stream|a1000"


def test_training_streams_refuse_test_fold():
    import pandas as pd
    import pytest

    from custom.stream_training import build_train_windows

    clips = pd.DataFrame({"fold": [0, 1], "label": [0, 1], "path": ["a", "b"], "filename": ["a", "b"]})
    with pytest.raises(AssertionError):
        build_train_windows(clips, [np.zeros(16000, np.float32)], 1.0, 1, "x", None, None)


def test_offline_alert_rules_are_causal_and_mask_tier1():
    import importlib.util

    import pandas as pd

    spec = importlib.util.spec_from_file_location("alert_rules_offline", Path(__file__).resolve().parents[1] / "analysis" / "alert_rules_offline.py")
    R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
    p = np.r_[np.full(30, 0.6), 0.95, np.full(9, 0.6)]
    w = pd.DataFrame({"p_distress": p, "tier1": True})
    c = R.rule_scores(w, "contrast")
    assert abs(c[30] - 0.35) < 1e-9          # a jump of 0.35 above a steady 0.6 background
    assert abs(c[20]) < 1e-9                 # steady background -> 0
    # causal: changing the FUTURE must not change the past score
    p2 = p.copy(); p2[35:] = 0.0
    assert np.allclose(R.rule_scores(pd.DataFrame({"p_distress": p2, "tier1": True}), "contrast")[:35], c[:35], equal_nan=True)
    w.loc[30, "tier1"] = False
    assert np.isnan(R.rule_scores(w, "contrast")[30]) and np.isnan(R.rule_scores(w, "raw")[30])  # gated windows never fire
    m = R.rule_scores(pd.DataFrame({"p_distress": [0.0, 0.3, 0.6], "tier1": True}), "mean3")
    assert np.allclose(m, [0.0, 0.15, 0.3])
