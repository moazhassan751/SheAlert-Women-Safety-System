"""Export YAMNet's own sound labels as a small TFLite "scream check" for the Android app (27 Dec 2026).

    raw 3 s window (48,000 float32 samples, 16 kHz mono)
      -> peak normalisation (x / max|x| if max > 1e-6), the same as the judge (export_phone_judge.py)
      -> YAMNet with Google's pre-trained AudioSet classifier (no training by us)
      -> for each class in CLASSES: the highest score over YAMNet's 0.96 s frames inside the window
      -> output "class_max" [8]; index 0 = Screaming (AudioSet class 11)

Why: the app's judge learned Distress only from spoken phrases (bachao, chhoro mujhe, help, madad karo), so screams
score low (phone test 26 Dec: 1 of 3 screams rang). YAMNet already knows "Screaming" from AudioSet.
analysis/scream_check.py measures whether that label separates screams from laughter, crying, talk and everyday sounds.

Parity (the rule for every TFLite export): FP32 and FP16 against the YAMNet SavedModel on real fold-2 custom clips
plus scream clips, silence and hiss; the loudest class must agree on 100 % of windows.
Result 27 Dec 2026: FP32 passes (max |diff| 4e-5, 100 % agreement); FP16 fails (99.2 %: one window of 122 changed its
loudest class; Screaming differs by up to 0.016). So the app uses the FP32 file (14.3 MB, same speed on the CPU).

Run (repo venv):  python android_export/export_phone_scream.py [--n-clips 30]
Writes output/phone_models/{shealert_scream_fp32.tflite, shealert_scream_fp16.tflite, phone_scream_parity.json}.
The app copy is shealert_android/app/src/main/assets/shealert_scream_fp32.tflite. Over 10 MB, so it is NOT
committed: run this script to make it (about 1 minute).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PIPE = Path(__file__).resolve().parents[1]
REPO = PIPE.parent
if str(PIPE) not in sys.path:
    sys.path.insert(0, str(PIPE))

import tensorflow as tf  # noqa: E402

N = 48000
LOCAL_YAMNET = REPO / "kaggle_custom" / "package" / "yamnet_savedmodel"
# (output index -> YAMNet class index, name); index 0 is the one the app's scream rule reads
CLASSES = [(11, "Screaming"), (6, "Shout"), (9, "Yell"), (10, "Children shouting"), (19, "Crying, sobbing"),
           (22, "Wail, moan"), (13, "Laughter"), (0, "Speech")]


class PhoneScream(tf.Module):
    def __init__(self, yamnet):
        super().__init__()
        self.yamnet = yamnet
        self.idx = tf.constant([c for c, _ in CLASSES], tf.int32)

    @tf.function(input_signature=[tf.TensorSpec(shape=[N], dtype=tf.float32, name="audio_window")])
    def __call__(self, audio_window):
        peak = tf.reduce_max(tf.abs(audio_window))
        x = tf.where(peak > 1e-6, audio_window / tf.maximum(peak, 1e-6), audio_window)
        scores, _, _ = self.yamnet(x)                                        # (frames, 521)
        return {"class_max": tf.reduce_max(tf.gather(scores, self.idx, axis=1), axis=0)}


def reference(clips, yamnet) -> np.ndarray:
    """Eager YAMNet SavedModel, the same steps in NumPy."""
    out = []
    for w in clips:
        peak = np.abs(w).max()
        x = w / max(peak, 1e-6) if peak > 1e-6 else w
        s, _, _ = yamnet(tf.constant(x, tf.float32))
        out.append(s.numpy()[:, [c for c, _ in CLASSES]].max(0))
    return np.array(out)


def run_tflite(blob: bytes, clips) -> tuple:
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    i, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    outs, ms = [], []
    for w in clips:
        it.set_tensor(i, w.astype(np.float32))
        t = time.perf_counter(); it.invoke(); ms.append(1000 * (time.perf_counter() - t))
        outs.append(it.get_tensor(o).copy())
    return np.array(outs), float(np.median(ms))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-clips", type=int, default=30, help="fold-2 clips per class and scream clips for the parity check")
    ap.add_argument("--out-dir", type=Path, default=PIPE / "output" / "phone_models")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    from custom.custom_data import load_custom_splits
    from custom.preprocessing import load_audio, make_window
    from models.yamnet_classifier import load_yamnet_backbone

    t0 = time.time()
    yamnet = load_yamnet_backbone(str(LOCAL_YAMNET) if LOCAL_YAMNET.exists() else None)
    module = PhoneScream(yamnet)
    data = REPO / "audio data set fyp"
    df = load_custom_splits(data / "custom dataset" / "dataset_fyp")
    pick = df[df.fold == 2].groupby("label", group_keys=False).apply(lambda g: g.sample(min(a.n_clips, len(g)), random_state=0))
    screams = sorted((data / "AudioSet_Screaming").rglob("*.wav"))
    screams = [screams[i] for i in np.random.default_rng(0).permutation(len(screams))[:a.n_clips]]
    clips = [make_window(load_audio(p), pad="zero", normalise=False) for p in list(pick.path) + screams]
    clips += [np.zeros(N, np.float32), 0.003 * np.random.default_rng(0).standard_normal(N).astype(np.float32)]  # silence, hiss
    ref = reference(clips, yamnet)
    tf_out = np.array([module(tf.constant(w))["class_max"].numpy() for w in clips])
    print(f"TF graph vs eager YAMNet: max |diff| {np.abs(tf_out - ref).max():.2e}, "
          f"class agreement {np.mean(tf_out.argmax(1) == ref.argmax(1)):.3f} ({time.time() - t0:.0f}s)", flush=True)

    report = dict(clips=f"{len(pick)} fold-2 custom clips ({a.n_clips} per class, seed 0) + {len(screams)} AudioSet_Screaming clips + silence + hiss",
                  weights="YAMNet SavedModel (kaggle_custom/package/yamnet_savedmodel), Google's AudioSet classifier, no training by us",
                  outputs=[{"index": i, "yamnet_class": c, "name": n} for i, (c, n) in enumerate(CLASSES)],
                  output_meaning="highest score over YAMNet's 0.96 s frames inside the 3 s window, after peak normalisation",
                  tf_graph_vs_eager=dict(max_abs_diff=float(np.abs(tf_out - ref).max()),
                                         class_agreement=float(np.mean(tf_out.argmax(1) == ref.argmax(1)))))
    fn = module.__call__.get_concrete_function()
    for name, fp16 in (("fp32", False), ("fp16", True)):
        conv = tf.lite.TFLiteConverter.from_concrete_functions([fn], module)
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        if fp16:
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.target_spec.supported_types = [tf.float16]
        blob = conv.convert()
        path = a.out_dir / f"shealert_scream_{name}.tflite"
        path.write_bytes(blob)
        out, ms = run_tflite(blob, clips)
        agree = float(np.mean(out.argmax(1) == ref.argmax(1)))
        report[name] = dict(file=path.name, size_mb=round(len(blob) / 2 ** 20, 2), max_abs_diff=float(np.abs(out - ref).max()),
                            screaming_max_abs_diff=float(np.abs(out[:, 0] - ref[:, 0]).max()), class_agreement=agree,
                            non_finite_windows=[int(i) for i in np.flatnonzero(~np.isfinite(out).all(1))],
                            host_cpu_median_ms=round(ms, 1), passed=agree == 1.0)
        print(f"{name}: {report[name]} ({time.time() - t0:.0f}s)", flush=True)
    report["app_file"] = "shealert_scream_fp32.tflite" if report["fp32"]["passed"] else None
    report["note"] = "the app uses FP32 (FP16 must pass parity to be used); host CPU latency is not Android latency"
    (a.out_dir / "phone_scream_parity.json").write_text(json.dumps(report, indent=2))
    return 0 if report["fp32"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
