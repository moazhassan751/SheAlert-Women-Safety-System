"""Export motion_rf_v2 (3 seed forests) for the Android app, plus a parity fixture.

Binary format (little endian), read by shealert_android .../MotionForest.kt:
  magic 'SARF', int32 version (1), int32 n_classes (4), int32 n_features (68), int32 n_forests
  per forest: int32 n_trees; per tree: int32 n_nodes; per node (sklearn order, left child = node + 1):
      int8 feature (-1 = leaf)
      internal: float64 threshold (go left when x <= threshold, x as float32), int32 right child
      leaf:     4 x float32 class probabilities (leaf value / its sum, as tree.predict_proba)
Prediction = mean over forests of the mean over trees (SeedAveragedForest), then 1 - P(Normal) is the motion score.

Checks (printed and saved in the fixture): a pure-numpy reader of the binary reproduces predict_proba on real windows
(max |diff|), and the fixture holds SYNTHETIC windows (no participant data) with their features and probabilities
for the Kotlin unit test.

Run from shealert_motion_pipeline/:  python -m src.export_rf_android
Writes ../shealert_android/app/src/main/assets/motion_rf_v2.bin (about 13 MB, not committed: rerun to make it)
       ../shealert_android/app/src/test/resources/motion_rf_fixture.json
"""
import json
import struct
from pathlib import Path

import numpy as np

from .baseline import window_features
from .config import ROOT
from .motion_ensemble import load_v2

ANDROID = ROOT.parent / "shealert_android" / "app" / "src"
N_CLASSES, N_FEATURES = 4, 68


def export(model, path: Path) -> None:
    buf = bytearray(b"SARF") + struct.pack("<4i", 1, N_CLASSES, N_FEATURES, len(model.forests))
    for f in model.forests:
        assert list(f.classes_) == list(range(N_CLASSES)), "every forest must know all 4 classes"
        buf += struct.pack("<i", len(f.estimators_))
        for est in f.estimators_:
            t = est.tree_
            buf += struct.pack("<i", t.node_count)
            for i in range(t.node_count):
                if t.children_left[i] == -1:
                    v = t.value[i, 0].astype(np.float64)
                    buf += struct.pack("<b4f", -1, *(v / v.sum()))
                else:
                    assert t.children_left[i] == i + 1
                    buf += struct.pack("<bdi", int(t.feature[i]), float(t.threshold[i]), int(t.children_right[i]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def read(path: Path):
    """Pure-numpy reader, the same walk as the Kotlin code."""
    b = path.read_bytes()
    assert b[:4] == b"SARF"
    _, nc, nf, nfor = struct.unpack_from("<4i", b, 4)
    o, forests = 20, []
    for _ in range(nfor):
        (nt,), o = struct.unpack_from("<i", b, o), o + 4
        trees = []
        for _ in range(nt):
            (nn,), o = struct.unpack_from("<i", b, o), o + 4
            feat, thr, right, leaf = np.zeros(nn, int), np.zeros(nn), np.zeros(nn, int), np.zeros((nn, nc))
            for i in range(nn):
                (feat[i],) = struct.unpack_from("<b", b, o); o += 1
                if feat[i] < 0:
                    leaf[i] = struct.unpack_from(f"<{nc}f", b, o); o += 4 * nc
                else:
                    thr[i], right[i] = struct.unpack_from("<di", b, o); o += 12
            trees.append((feat, thr, right, leaf))
        forests.append(trees)
    return forests


def predict(forests, F):
    out = np.zeros((len(F), N_CLASSES))
    for trees in forests:
        acc = np.zeros((len(F), N_CLASSES))
        for feat, thr, right, leaf in trees:
            for r, x in enumerate(F.astype(np.float32)):
                n = 0
                while feat[n] >= 0:
                    n = n + 1 if float(x[feat[n]]) <= thr[n] else right[n]
                acc[r] += leaf[n]
        out += acc / len(trees)
    return out / len(forests)


def synthetic_windows(n, rng):
    """Phone-like windows: gravity in a random orientation + body motion + noise (not participant data)."""
    t = np.arange(100) / 50.0
    W = np.zeros((n, 100, 6), np.float32)
    for i in range(n):
        u = rng.normal(size=3); u /= np.linalg.norm(u)
        amp, hz = rng.uniform(0, 12) * rng.random() ** 2, rng.uniform(0.5, 6)
        body = amp * np.sin(2 * np.pi * hz * t[:, None] + rng.uniform(0, 6, 3)) * rng.normal(size=3)
        W[i, :, :3] = 9.81 * u + body + rng.normal(scale=rng.uniform(0.02, 1.0), size=(100, 3))
        W[i, :, 3:] = rng.uniform(0, 4) * np.sin(2 * np.pi * hz * t[:, None] + rng.uniform(0, 6, 3)) + rng.normal(scale=0.05, size=(100, 3))
    W[0, :, :3] = [0.0, 0.0, 9.81]; W[0, :, 3:] = 0.0          # a phone lying still: zero-variance channels
    return W


def main():
    model = load_v2(ROOT / "models" / "motion_rf_v2")
    path = ANDROID / "main" / "assets" / "motion_rf_v2.bin"
    export(model, path)
    print(f"wrote {path} ({path.stat().st_size / 2 ** 20:.1f} MB)", flush=True)
    forests = read(path)

    rng = np.random.default_rng(0)
    W = synthetic_windows(60, rng)
    F = window_features(W, kind="invariant")
    ref = model.predict_proba(F)
    mine = predict(forests, F)
    print(f"synthetic windows: numpy reader vs scikit-learn max |diff| {np.abs(mine - ref).max():.2e}", flush=True)

    real = {}
    try:   # real windows stay on this machine: only the agreement number is printed
        from .config import load_config
        from .windowing import load_recordings, make_windows
        import copy
        cfg = load_config(); cfg4 = copy.deepcopy(cfg); cfg4["classes"] = list(cfg["final_model"]["classes"])
        X, _ = make_windows(cfg4, load_recordings(cfg4))
        idx = np.random.default_rng(1).choice(len(X), 150, replace=False)
        Fr = window_features(X[idx], kind="invariant")
        real = dict(windows=150, max_abs_diff=float(np.abs(predict(forests, Fr) - model.predict_proba(Fr)).max()))
        print(f"real windows: numpy reader vs scikit-learn {real}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"real-window check skipped: {e}")

    fx = ANDROID / "test" / "resources" / "motion_rf_fixture.json"
    fx.parent.mkdir(parents=True, exist_ok=True)
    fx.write_text(json.dumps(dict(
        note="SYNTHETIC windows (no participant data); features = src/baseline.window_features(kind='invariant'); "
             "probabilities = motion_rf_v2 predict_proba",
        windows=W.astype(np.float64).tolist(), features=F.astype(np.float64).tolist(), proba=ref.tolist(),
        reader_check=dict(synthetic_max_abs_diff=float(np.abs(mine - ref).max()), real=real))))
    print(f"wrote {fx}")


if __name__ == "__main__":
    main()
