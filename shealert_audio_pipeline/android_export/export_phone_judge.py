"""Export the experiment-5 audio judge as ONE TFLite model for the Android app:

    raw 3 s window (48,000 float32 samples, 16 kHz mono)
      -> peak normalisation (x / max|x| if max > 1e-6)           = custom.preprocessing.make_window
      -> YAMNet embeddings -> mean + max (2048)                    = hard_negatives.stream_features
      -> Whisper-tiny log-mel of the window alone (300 frames)     = stream_whisper.encode_short
         -> encoder (150 frames, positional embeddings 0..149) -> mean + max (768)
      -> Ridge (folded dense, softmax) and MLP M0 (standardised), averaged ('ens')  = demo/live_listen.BoostJudge
      -> probabilities [Distress, Aggression, Normal]

The Whisper encoder is rebuilt with TensorFlow ops from the openai-whisper 'tiny' weights. The STFT is two matrix
products with fixed DFT matrices, because the TFLite FFT op needs a power-of-two length and Whisper uses 400.
Weights: output/stream_boost/models (experiment 5's saved judge, trained on folds 1-4).

Parity (the rule for every TFLite export): FP32 and FP16 against the Python pipeline on real fold-2 custom clips;
class agreement must be 100 %. The report goes next to the models.

Run (repo venv):  python android_export/export_phone_judge.py [--n-clips 30]
Writes output/phone_models/{shealert_judge_fp32.tflite, shealert_judge_fp16.tflite, phone_judge_parity.json}.
The .tflite files are over 10 MB and are NOT committed: run this script to make them (about 3 minutes).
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
N_FFT, HOP, N_MELS, FRAMES = 400, 160, 80, 300
LOCAL_YAMNET = REPO / "kaggle_custom" / "package" / "yamnet_savedmodel"


def whisper_weights():
    import torch
    import whisper
    from whisper.audio import mel_filters

    m = whisper.load_model("tiny", device="cpu")
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in m.encoder.state_dict().items()}
    sd["mel_filters"] = mel_filters("cpu", N_MELS).numpy().astype(np.float32)          # (80, 201)
    sd["hann"] = torch.hann_window(N_FFT).numpy().astype(np.float32)                    # periodic, as torch.stft
    return sd, m.dims.n_audio_head


class PhoneJudge(tf.Module):
    def __init__(self, yamnet, sd, n_head, ridge, mlp, mean, scale):
        super().__init__()
        self.yamnet, self.sd, self.n_head, self.mlp = yamnet, sd, n_head, mlp
        n, k = np.arange(N_FFT)[:, None], np.arange(N_FFT // 2 + 1)[None, :]
        ang = 2 * np.pi * n * k / N_FFT
        self.cos = tf.constant((np.cos(ang) * sd["hann"][:, None]).astype(np.float32))   # window folded into the DFT
        self.sin = tf.constant((np.sin(ang) * sd["hann"][:, None]).astype(np.float32))
        self.melT = tf.constant(sd["mel_filters"].T)
        self.ridge_k = tf.constant(ridge["kernel"].astype(np.float32))
        self.ridge_b = tf.constant(ridge["bias"].astype(np.float32))
        self.mean = tf.constant(mean.astype(np.float32))
        self.scale = tf.constant(scale.astype(np.float32))
        self.w = {k: tf.constant(v) for k, v in sd.items() if k not in ("mel_filters", "hann")}

    # ---- Whisper pieces
    def log_mel(self, x):
        xp = tf.concat([tf.reverse(x[1:N_FFT // 2 + 1], [0]), x, tf.reverse(x[-(N_FFT // 2 + 1):-1], [0])], 0)   # reflect
        frames = tf.signal.frame(xp, N_FFT, HOP)[:FRAMES]                       # (300, 400): last frame dropped
        re, im = tf.matmul(frames, self.cos), tf.matmul(frames, self.sin)
        mel = tf.matmul(re * re + im * im, self.melT)                            # (300, 80)
        lg = tf.math.log(tf.maximum(mel, 1e-10)) / np.log(10.0)
        # FP16 weight storage turns the 1e-10 floor into 0, so digital silence would give log(0) = -inf and NaN later;
        # -10 is exactly what Whisper's 1e-10 floor gives.
        lg = tf.where(tf.math.is_finite(lg), lg, tf.fill(tf.shape(lg), -10.0))
        lg = tf.maximum(lg, tf.reduce_max(lg) - 8.0)
        return (lg + 4.0) / 4.0

    def ln(self, x, p):
        mu, var = tf.nn.moments(x, axes=[-1], keepdims=True)
        return (x - mu) / tf.sqrt(var + 1e-5) * self.w[p + ".weight"] + self.w[p + ".bias"]

    def lin(self, x, p, bias=True):
        y = tf.matmul(x, self.w[p + ".weight"], transpose_b=True)
        return y + self.w[p + ".bias"] if bias else y

    def conv(self, x, p, stride):
        k = tf.transpose(self.w[p + ".weight"], [2, 1, 0])                       # torch (out, in, k) -> tf (k, in, out)
        x = tf.pad(x, [[0, 0], [1, 1], [0, 0]])
        return tf.nn.conv1d(x, k, stride=stride, padding="VALID") + self.w[p + ".bias"]

    def encoder(self, mel):
        x = tf.nn.gelu(self.conv(mel[None], "conv1", 1), approximate=False)
        x = tf.nn.gelu(self.conv(x, "conv2", 2), approximate=False)[0]           # (150, 384)
        x = x + self.w["positional_embedding"][: FRAMES // 2]
        d = x.shape[-1]
        h, dh = self.n_head, d // self.n_head
        sc = float(dh) ** -0.25
        for i in range(len([k for k in self.w if k.endswith(".attn.query.weight")])):
            b = f"blocks.{i}"
            y = self.ln(x, b + ".attn_ln")
            q = tf.transpose(tf.reshape(self.lin(y, b + ".attn.query"), [-1, h, dh]), [1, 0, 2]) * sc
            k = tf.transpose(tf.reshape(self.lin(y, b + ".attn.key", bias=False), [-1, h, dh]), [1, 2, 0]) * sc
            v = tf.transpose(tf.reshape(self.lin(y, b + ".attn.value"), [-1, h, dh]), [1, 0, 2])
            a = tf.matmul(tf.nn.softmax(tf.matmul(q, k), axis=-1), v)            # (h, T, dh)
            x = x + self.lin(tf.reshape(tf.transpose(a, [1, 0, 2]), [-1, d]), b + ".attn.out")
            y = self.ln(x, b + ".mlp_ln")
            x = x + self.lin(tf.nn.gelu(self.lin(y, b + ".mlp.0"), approximate=False), b + ".mlp.2")
        return self.ln(x, "ln_post")

    @tf.function(input_signature=[tf.TensorSpec(shape=[N], dtype=tf.float32, name="audio_window")])
    def __call__(self, audio_window):
        peak = tf.reduce_max(tf.abs(audio_window))
        x = tf.where(peak > 1e-6, audio_window / tf.maximum(peak, 1e-6), audio_window)
        _, emb, _ = self.yamnet(x)
        yfeat = tf.concat([tf.reduce_mean(emb, 0), tf.reduce_max(emb, 0)], 0)
        enc = self.encoder(self.log_mel(x))
        wfeat = tf.concat([tf.reduce_mean(enc, 0), tf.reduce_max(enc, 0)], 0)
        f = tf.concat([yfeat, wfeat], 0)[None]                                    # (1, 2816)
        p_ridge = tf.nn.softmax(tf.matmul(f, self.ridge_k) + self.ridge_b)
        p_mlp = self.mlp((f - self.mean) / self.scale, training=False)
        return {"probabilities": 0.5 * (p_ridge + p_mlp)[0]}


def reference(clips, yamnet, wmodel, judge):
    """The Python pipeline: what the validated numbers were computed with."""
    from custom.preprocessing import make_window
    from custom.stream_whisper import encode_short
    out = []
    for w in clips:
        win = make_window(w, pad="zero")
        _, e, _ = yamnet(tf.constant(win, tf.float32))
        e = e.numpy()
        f = np.concatenate([e.mean(0), e.max(0), encode_short(wmodel, [win])[0]])[None]
        out.append(judge.proba(f)[0])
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
    ap.add_argument("--n-clips", type=int, default=30, help="fold-2 clips per class for the parity check")
    ap.add_argument("--out-dir", type=Path, default=PIPE / "output" / "phone_models")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    import whisper
    from custom.custom_data import load_custom_splits
    from custom.preprocessing import load_audio, make_window
    from demo.live_listen import BoostJudge
    from models.yamnet_classifier import load_yamnet_backbone

    t0 = time.time()
    yamnet = load_yamnet_backbone(str(LOCAL_YAMNET) if LOCAL_YAMNET.exists() else None)
    boost = PIPE / "output" / "stream_boost" / "models"
    judge = BoostJudge("ens", boost)
    sd, n_head = whisper_weights()
    ridge = np.load(boost / "boost_ridge_dense.npz")
    sc = np.load(boost / "boost_mlp_scaler.npz")
    module = PhoneJudge(yamnet, sd, n_head, ridge, judge.mlps[0], sc["mean"], sc["scale"])

    df = load_custom_splits(REPO / "audio data set fyp" / "custom dataset" / "dataset_fyp")
    pick = df[df.fold == 2].groupby("label", group_keys=False).apply(lambda g: g.sample(min(a.n_clips, len(g)), random_state=0))
    clips = [make_window(load_audio(p), pad="zero", normalise=False) for p in pick.path]
    clips += [np.zeros(N, np.float32), 0.003 * np.random.default_rng(0).standard_normal(N).astype(np.float32)]  # silence, hiss
    ref = reference(clips, yamnet, whisper.load_model("tiny", device="cpu"), judge)
    tf_out = np.array([module(tf.constant(w))["probabilities"].numpy() for w in clips])
    print(f"TF graph vs Python pipeline: max |diff| {np.abs(tf_out - ref).max():.2e}, "
          f"class agreement {np.mean(tf_out.argmax(1) == ref.argmax(1)):.3f} ({time.time() - t0:.0f}s)", flush=True)

    report = dict(clips=f"{len(pick)} fold-2 custom clips ({a.n_clips} per class, seed 0) + silence + hiss",
                  weights="output/stream_boost/models (experiment 5 judge, folds 1-4) + openai-whisper tiny + YAMNet",
                  tf_graph_vs_python=dict(max_abs_diff=float(np.abs(tf_out - ref).max()),
                                          class_agreement=float(np.mean(tf_out.argmax(1) == ref.argmax(1)))))
    fn = module.__call__.get_concrete_function()
    for name, fp16 in (("fp32", False), ("fp16", True)):
        conv = tf.lite.TFLiteConverter.from_concrete_functions([fn], module)
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        if fp16:
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.target_spec.supported_types = [tf.float16]
        blob = conv.convert()
        path = a.out_dir / f"shealert_judge_{name}.tflite"
        path.write_bytes(blob)
        out, ms = run_tflite(blob, clips)
        bad = [int(i) for i in np.flatnonzero(~np.isfinite(out).all(1))]
        agree = float(np.mean(out.argmax(1) == ref.argmax(1)))
        report[name] = dict(file=path.name, size_mb=round(len(blob) / 2 ** 20, 2), max_abs_diff=float(np.abs(out - ref).max()),
                            p_distress_max_abs_diff=float(np.abs(out[:, 0] - ref[:, 0]).max()), class_agreement=agree, non_finite_windows=bad,
                            host_cpu_median_ms=round(ms, 1), passed=agree == 1.0)
        print(f"{name}: {report[name]} ({time.time() - t0:.0f}s)", flush=True)
    report["note"] = "host CPU latency is not Android latency; measure on the phone"
    (a.out_dir / "phone_judge_parity.json").write_text(json.dumps(report, indent=2))
    return 0 if report["fp32"]["passed"] and report["fp16"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
