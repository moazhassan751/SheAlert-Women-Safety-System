"""SheAlert Step 1B: End-to-End Fine-Tuning Pipeline (FR-4.4).

Fine-tunes the upper convolutional layers of YAMNet (layers 13 and 14)
alongside the 2048-dimensional dual-pooling SheAlert safety head.
Specifically targets adapting acoustic representations to Urdu distress speech
and human vocal tract prosody, overcoming the frozen AudioSet bottleneck.

Features:
- Condition 3 Cleaned Labels: Re-labels 'anxious-only' machine tags to Normal,
  pruning ambiguous keyword conflicts.
- Cost-Sensitive Loss: Weighted categorical cross-entropy (w_Distress = 1.3).
- Differentiable End-to-End Gradient Graph: Waves -> YAMNet -> Dual Pooling -> Head.
- In-Memory Pre-Loaded Audio Cache: Eliminates repetitive disk I/O for 35ms/step execution.
- Granular Per-Source Evaluation: Directly tracks UrduSpeech and UrduSER distress recall.
"""

import sys
import os
import argparse
import time
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple, Set, Optional

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score, precision_score

# Ensure pipeline root is in sys.path
PIPELINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))

import config
from utils import resolve_relative_path
from models.yamnet_classifier import (
    apply_finetuned_yamnet_weights,
    load_yamnet_backbone,
    build_classifier_head,
    LABEL_TO_INDEX,
    INDEX_TO_LABEL,
    NUM_CLASSES,
)

SEED = 42
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)


def parse_args():
    parser = argparse.ArgumentParser(description="End-to-End Fine-Tuning of YAMNet upper conv blocks.")
    parser.add_argument(
        "--splits-file",
        type=Path,
        default=config.OUTPUT_DIR / "splits.csv",
        help="Path to splits.csv.",
    )
    parser.add_argument(
        "--val-fold",
        type=str,
        default="2",
        help="Anchor validation fold to benchmark (default: '2').",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of fine-tuning epochs (early stopping enabled).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-5,
        help="Initial learning rate for Adam optimizer.",
    )
    parser.add_argument(
        "--distress-weight",
        type=float,
        default=1.0,
        help="Loss multiplier for Distress class.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size for stable BatchNorm and gradient updates.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PIPELINE_ROOT / "stage1_verification" / "e2e_anchor_fold2",
        help="Output directory for fine-tuned weights and evaluation metrics.",
    )
    parser.add_argument(
        "--max-train-clips",
        type=int,
        default=None,
        help="Optional cap on training clips for testing.",
    )
    parser.add_argument(
        "--max-val-clips",
        type=int,
        default=0,
        help="Cap on validation clips (0 = use full fold, recommended for final run).",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=2,
        help="Number of linear LR warmup epochs before cosine decay.",
    )
    parser.add_argument(
        "--grad-clip-norm",
        type=float,
        default=1.0,
        help="Global gradient norm clipping threshold to prevent catastrophic forgetting.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        default=True,
        help="Stream audio on-the-fly from disk to prevent RAM exhaustion (zero RAM cache).",
    )
    parser.add_argument(
        "--cache-ram",
        action="store_true",
        default=False,
        help="Cache audio waveforms in RAM (only recommended if RAM >= 16GB).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Early stopping patience (epochs without composite score improvement).",
    )
    return parser.parse_args()


def load_audio_waveform(filepath: Path, target_sr: int = 16000, target_duration: float = 3.0) -> np.ndarray:
    """Loads audio file, converts to 16 kHz mono float32 array, standardized to target_duration."""
    try:
        y, sr = sf.read(str(filepath), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if sr != target_sr:
            from math import gcd
            import scipy.signal as signal
            g = gcd(int(target_sr), int(sr))
            y = signal.resample_poly(y, target_sr // g, sr // g).astype(np.float32)
    except Exception:
        y, _ = librosa.load(str(filepath), sr=target_sr, mono=True)

    target_samples = int(target_sr * target_duration)  # Exactly 48,000 samples
    if len(y) < target_samples:
        y = np.pad(y, (0, target_samples - len(y)), mode="constant")
    elif len(y) > target_samples:
        start = (len(y) - target_samples) // 2
        y = y[start : start + target_samples]

    max_val = np.max(np.abs(y))
    if max_val > 1e-6:
        y = y / max_val

    return y.astype(np.float32)


def get_problematic_filenames() -> Tuple[Set[str], Set[str]]:
    """Loads suspect and multi-match lists from label_check/."""
    suspect_path = PIPELINE_ROOT / "label_check" / "suspect_rows.csv"
    multi_path = PIPELINE_ROOT / "label_check" / "multi_match_rows.csv"

    if suspect_path.exists() and multi_path.exists():
        df_sus = pd.read_csv(suspect_path)
        df_multi = pd.read_csv(multi_path)
        anxious_only = set(df_sus[df_sus["suspect_reason"] == "distress_only_anxious"]["clip_filename"])
        threat_only = set(df_sus[df_sus["suspect_reason"] == "aggression_only_threat"]["clip_filename"])
        multi_only = set(df_multi["clip_filename"])
        drop_set = threat_only.union(multi_only)
    else:
        anxious_only = set()
        drop_set = set()

    return anxious_only, drop_set


def prepare_datasets(
    splits_df: pd.DataFrame,
    val_fold: str,
    anxious_only: Set[str],
    drop_set: Set[str],
    max_train_clips: Optional[int] = None,
    max_val_clips: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Filters clips according to Condition 3 and partitions into train and val lists."""
    train_records = []
    val_records = []

    for _, row in splits_df.iterrows():
        fn = Path(row["filepath"]).name
        label = row["label"]
        src = row["source_dataset"]
        fold = str(row["fold"])

        # Condition 3 Label Filtering & Re-labeling
        if fn in drop_set:
            continue
        elif fn in anxious_only:
            label = "Normal"  # Re-label anxious conversational speech to Normal

        record = {
            "filepath": row["filepath"],
            "filename": fn,
            "label_str": label,
            "label_idx": LABEL_TO_INDEX[label],
            "source_dataset": src,
            "fold": fold,
        }

        if fold == val_fold:
            val_records.append(record)
        else:
            train_records.append(record)

    # Stratified / Balanced class sampling if capped
    if max_train_clips is not None and len(train_records) > max_train_clips:
        per_class_train = max_train_clips // NUM_CLASSES
        stratified_train = []
        np.random.seed(SEED)
        for c in range(NUM_CLASSES):
            c_recs = [r for r in train_records if r["label_idx"] == c]
            c_urdu = [r for r in c_recs if r["source_dataset"] in ["urduspeech", "urduser", "realworld_urdu", "audioset_scream"]]
            c_other = [r for r in c_recs if r["source_dataset"] not in ["urduspeech", "urduser", "realworld_urdu", "audioset_scream"]]
            if len(c_urdu) >= per_class_train:
                chosen_idx = np.random.choice(len(c_urdu), per_class_train, replace=False)
                stratified_train.extend([c_urdu[i] for i in chosen_idx])
            else:
                stratified_train.extend(c_urdu)
                need = per_class_train - len(c_urdu)
                if len(c_other) > need:
                    chosen_other = np.random.choice(len(c_other), need, replace=False)
                    stratified_train.extend([c_other[i] for i in chosen_other])
                else:
                    stratified_train.extend(c_other)
        train_records = stratified_train

    # Stratified / Balanced validation sampling if capped
    if max_val_clips and len(val_records) > max_val_clips:
        per_class_val = max_val_clips // NUM_CLASSES
        stratified_val = []
        np.random.seed(SEED)
        for c in range(NUM_CLASSES):
            c_recs = [r for r in val_records if r["label_idx"] == c]
            c_urdu = [r for r in c_recs if r["source_dataset"] in ["urduspeech", "urduser", "realworld_urdu", "audioset_scream"]]
            c_other = [r for r in c_recs if r["source_dataset"] not in ["urduspeech", "urduser", "realworld_urdu", "audioset_scream"]]
            if len(c_urdu) >= per_class_val:
                chosen_idx = np.random.choice(len(c_urdu), per_class_val, replace=False)
                stratified_val.extend([c_urdu[i] for i in chosen_idx])
            else:
                stratified_val.extend(c_urdu)
                need = per_class_val - len(c_urdu)
                if len(c_other) > need:
                    chosen_other = np.random.choice(len(c_other), need, replace=False)
                    stratified_val.extend([c_other[i] for i in chosen_other])
                else:
                    stratified_val.extend(c_other)
        val_records = stratified_val

    return train_records, val_records


def pre_cache_waveforms(records: List[Dict[str, Any]], desc: str = "Audio") -> List[Dict[str, Any]]:
    """Loads audio files sequentially into memory with real-time progress logging."""
    print(f"Loading {len(records)} {desc} audio clips into RAM...", flush=True)
    t0 = time.time()
    cached = []
    skipped = 0
    total = len(records)

    for idx, rec in enumerate(records):
        abs_p = resolve_relative_path(rec["filepath"])
        if not abs_p.exists():
            skipped += 1
            continue
        try:
            wav = load_audio_waveform(abs_p)
            cached.append({
                "waveform": wav,
                "label_idx": rec["label_idx"],
                "source_dataset": rec["source_dataset"],
                "filename": rec["filename"],
            })
        except Exception:
            skipped += 1

        if (idx + 1) % 50 == 0 or (idx + 1) == total:
            elapsed = time.time() - t0
            rate = (idx + 1) / elapsed if elapsed > 0 else 0
            print(f"  [{desc}] {idx+1}/{total} clips loaded ({rate:.1f} clips/s, {elapsed:.1f}s elapsed)...", flush=True)

    total_time = time.time() - t0
    print(f"Finished loading {len(cached)} {desc} clips in {total_time:.1f}s ({skipped} skipped).\n", flush=True)
    return cached



def evaluate_model(
    yamnet_model: Any,
    classifier_head: tf.keras.Model,
    val_data: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Runs full inference over validation set and computes granular metrics."""
    preds = []
    targets = []
    sources = []

    @tf.function(input_signature=[tf.TensorSpec(shape=[48000], dtype=tf.float32)])
    def eval_step(wav):
        _, embs, _ = yamnet_model(wav)
        mean_emb = tf.reduce_mean(embs, axis=0)
        max_emb = tf.reduce_max(embs, axis=0)
        dual_emb = tf.expand_dims(tf.concat([mean_emb, max_emb], axis=0), 0)
        return classifier_head(dual_emb, training=False)

    total = len(val_data)
    for idx, item in enumerate(val_data):
        if "waveform" in item:
            wav = item["waveform"]
        else:
            abs_p = resolve_relative_path(item["filepath"])
            if not abs_p.exists():
                continue
            try:
                wav = load_audio_waveform(abs_p)
            except Exception:
                continue

        wav_t = tf.constant(wav, dtype=tf.float32)
        probs = eval_step(wav_t).numpy()[0]
        pred_idx = int(np.argmax(probs))

        preds.append(pred_idx)
        targets.append(item["label_idx"])
        sources.append(item["source_dataset"])

        if (idx + 1) % 500 == 0 or (idx + 1) == total:
            print(f"  [Validation] {idx+1}/{total} evaluated...", flush=True)

    preds = np.array(preds)
    targets = np.array(targets)
    sources = np.array(sources)

    macro_f1 = f1_score(targets, preds, average="macro") * 100.0
    recalls = recall_score(targets, preds, average=None, labels=[0, 1, 2]) * 100.0

    # Per-source breakdowns
    def get_source_rec(src_name: str, target_class: int) -> float:
        mask = (sources == src_name) & (targets == target_class)
        if np.sum(mask) == 0:
            return 0.0
        return float(np.mean(preds[mask] == target_class) * 100.0)

    urduspeech_distress = get_source_rec("urduspeech", 0)
    urduser_distress = get_source_rec("urduser", 0)
    scream_distress = get_source_rec("audioset_scream", 0)
    urduspeech_aggr = get_source_rec("urduspeech", 1)
    urduser_aggr = get_source_rec("urduser", 1)

    # Normal speech false alarms
    speech_normal_mask = (targets == 2) & np.isin(sources, ["urduspeech", "urduser", "realworld_urdu"])
    speech_normal_fa = float(np.mean(preds[speech_normal_mask] != 2) * 100.0) if np.sum(speech_normal_mask) > 0 else 0.0

    return {
        "macro_f1": macro_f1,
        "distress_recall": recalls[0],
        "aggression_recall": recalls[1],
        "normal_recall": recalls[2],
        "urduspeech_distress_rec": urduspeech_distress,
        "urduser_distress_rec": urduser_distress,
        "scream_distress_rec": scream_distress,
        "urduspeech_aggr_rec": urduspeech_aggr,
        "urduser_aggr_rec": urduser_aggr,
        "speech_normal_fa": speech_normal_fa,
        "confusion_matrix": confusion_matrix(targets, preds, labels=[0, 1, 2]).tolist(),
    }


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("SheAlert Step 1B: End-to-End Fine-Tuning Pipeline (FR-4.4)")
    print(f"Validation Anchor Fold: {args.val_fold} | Max Epochs: {args.epochs}")
    print(f"Learning Rate: {args.lr} | Distress Weight: {args.distress_weight}")
    print("=" * 75)

    # 1. Load splits and Condition 3 label rules
    splits_df = pd.read_csv(args.splits_file)
    anxious_only, drop_set = get_problematic_filenames()
    print(f"Condition 3 rules loaded: {len(anxious_only)} anxious re-mapped to Normal, {len(drop_set)} ambiguous dropped.")

    train_recs, val_recs = prepare_datasets(
        splits_df,
        args.val_fold,
        anxious_only,
        drop_set,
        args.max_train_clips,
        args.max_val_clips,
    )
    print(f"Dataset split: {len(train_recs)} training clips, {len(val_recs)} validation clips.", flush=True)

    # 2. Audio loading strategy (Streaming vs RAM cache)
    if args.cache_ram:
        train_data = pre_cache_waveforms(train_recs, desc="Training")
        val_data = pre_cache_waveforms(val_recs, desc="Validation")
    else:
        print("\nStreaming mode active: zero RAM caching, clips loaded on-the-fly from disk (<150 MB RAM).", flush=True)
        train_data = train_recs
        val_data = val_recs

    # 3. Load YAMNet backbone & identify trainable upper layers
    print("\nLoading pre-trained YAMNet backbone...")
    yamnet_model = load_yamnet_backbone()
    y = yamnet_model._yamnet

    # Target layers 13 and 14 for fine-tuning
    target_vars = [v for v in y.variables if "layer14" in v.name or "layer13" in v.name]
    yamnet_trainable = [v for v in target_vars if "kernel" in v.name or "beta" in v.name]
    print(f"Unfreezing {len(yamnet_trainable)} trainable weights in YAMNet blocks 13 & 14.")

    # 4. Load baseline classifier head (warm start)
    head_checkpoint = config.OUTPUT_DIR / "models" / "stage1_head_best.keras"
    if head_checkpoint.exists():
        print(f"Loading trained baseline head from {head_checkpoint.name} (warm start)...")
        head = tf.keras.models.load_model(str(head_checkpoint))
    else:
        print("Building fresh classifier head...")
        head = build_classifier_head(embedding_dim=2048, num_classes=NUM_CLASSES)

    all_trainable = yamnet_trainable + head.trainable_variables
    print(f"Total trainable parameters: {sum(np.prod(v.shape) for v in all_trainable):,} weights.")

    # 5. Baseline Evaluation (Before Fine-Tuning)
    print("\nEvaluating baseline (frozen) performance on validation fold...")
    metrics_before = evaluate_model(yamnet_model, head, val_data)
    print(f"  [Baseline] Macro F1: {metrics_before['macro_f1']:.2f}% | Distress Rec: {metrics_before['distress_recall']:.2f}%")
    print(f"  [Baseline] UrduSpeech Distress: {metrics_before['urduspeech_distress_rec']:.2f}% | UrduSER Distress: {metrics_before['urduser_distress_rec']:.2f}%")
    print(f"  [Baseline] AudioSet Scream: {metrics_before['scream_distress_rec']:.2f}% | Normal FA: {metrics_before['speech_normal_fa']:.2f}%")

    # 6. Optimizer, LR Schedule & Gradient-Safe Train Step
    class_weights = tf.constant([args.distress_weight, 1.0, 1.0], dtype=tf.float32)

    num_batches = max(1, (len(train_data) + args.batch_size - 1) // args.batch_size)
    warmup_steps = args.warmup_epochs * num_batches
    total_steps = args.epochs * num_batches

    class WarmupCosineDecay(tf.keras.optimizers.schedules.LearningRateSchedule):
        """Linear warmup followed by cosine decay — standard for fine-tuning pre-trained networks."""
        def __init__(self, base_lr, warmup_steps, total_steps, alpha=0.01):
            super().__init__()
            self.base_lr = base_lr
            self.warmup_steps = warmup_steps
            self.total_steps = total_steps
            self.alpha = alpha

        def __call__(self, step):
            step = tf.cast(step, tf.float32)
            warmup = tf.cast(self.warmup_steps, tf.float32)
            total = tf.cast(self.total_steps, tf.float32)
            warmup_lr = self.base_lr * (step / tf.maximum(warmup, 1.0))
            progress = tf.clip_by_value(
                (step - warmup) / tf.maximum(total - warmup, 1.0), 0.0, 1.0
            )
            cosine_lr = self.base_lr * (
                self.alpha + (1.0 - self.alpha) * 0.5 * (
                    1.0 + tf.math.cos(tf.constant(np.pi, dtype=tf.float32) * progress)
                )
            )
            return tf.where(step < warmup, warmup_lr, cosine_lr)

        def get_config(self):
            return {"base_lr": self.base_lr, "warmup_steps": self.warmup_steps,
                    "total_steps": self.total_steps, "alpha": self.alpha}

    lr_schedule = WarmupCosineDecay(args.lr, warmup_steps, total_steps, alpha=0.01)
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
    clip_norm = args.grad_clip_norm

    print(f"LR Schedule: Warmup ({args.warmup_epochs} ep, {warmup_steps} steps) + Cosine Decay to {args.lr * 0.01:.2e}")
    print(f"Gradient Clipping: global norm <= {clip_norm}")

    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=[None, 48000], dtype=tf.float32),
            tf.TensorSpec(shape=[None], dtype=tf.int32),
        ]
    )
    def train_step(wav_batch, label_batch):
        with tf.GradientTape() as tape:
            def dual_pool_one(wav):
                _, embs, _ = yamnet_model(wav)
                mean_emb = tf.reduce_mean(embs, axis=0)
                max_emb = tf.reduce_max(embs, axis=0)
                return tf.concat([mean_emb, max_emb], axis=0)

            dual_emb = tf.map_fn(
                dual_pool_one,
                wav_batch,
                fn_output_signature=tf.TensorSpec(shape=[2048], dtype=tf.float32),
            )
            probs = head(dual_emb, training=False)

            sample_weight = tf.gather(class_weights, label_batch)
            one_hot = tf.one_hot(label_batch, NUM_CLASSES)
            loss = tf.reduce_mean(
                tf.reduce_sum(
                    -one_hot * tf.math.log(tf.clip_by_value(probs, 1e-7, 1.0)),
                    axis=1,
                ) * sample_weight
            )

        grads = tape.gradient(loss, all_trainable)
        grads = [g if g is not None else tf.zeros_like(v) for g, v in zip(grads, all_trainable)]
        clipped_grads, _global_norm = tf.clip_by_global_norm(grads, clip_norm)
        optimizer.apply_gradients(zip(clipped_grads, all_trainable))
        return loss

    # 7. Training Loop with Early Stopping & Composite Checkpoint
    print(f"\nStarting End-to-End Fine-Tuning ({args.epochs} epochs, patience={args.patience})...")
    best_composite = -1.0
    best_epoch = 0
    patience_counter = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        t_epoch_start = time.time()
        np.random.shuffle(train_data)
        running_loss = 0.0
        completed_clips = 0

        for batch_start in range(0, len(train_data), args.batch_size):
            batch_items = train_data[batch_start:batch_start + args.batch_size]
            waveforms = []
            labels = []
            for item in batch_items:
                if "waveform" in item:
                    wav = item["waveform"]
                else:
                    abs_p = resolve_relative_path(item["filepath"])
                    if not abs_p.exists():
                        continue
                    try:
                        wav = load_audio_waveform(abs_p)
                    except Exception:
                        continue
                waveforms.append(wav)
                labels.append(item["label_idx"])

            if not waveforms:
                continue
            wav_batch = tf.constant(np.stack(waveforms), dtype=tf.float32)
            label_batch = tf.constant(np.asarray(labels, dtype=np.int32), dtype=tf.int32)
            loss_val = train_step(wav_batch, label_batch)
            running_loss += float(loss_val)
            completed_clips += len(waveforms)

            batch_number = batch_start // args.batch_size + 1
            if batch_number % 16 == 0:
                print(
                    f"  [Epoch {epoch}] Batch {batch_number}/{num_batches} "
                    f"| Avg Loss: {running_loss/max(completed_clips//args.batch_size, 1):.4f}",
                    flush=True,
                )

        epoch_loss = running_loss / num_batches
        epoch_time = time.time() - t_epoch_start

        # Validate after each epoch
        val_metrics = evaluate_model(yamnet_model, head, val_data)
        val_macro = val_metrics["macro_f1"]
        val_dist = val_metrics["distress_recall"]
        val_urdu_dist = val_metrics["urduspeech_distress_rec"]
        val_user_dist = val_metrics["urduser_distress_rec"]
        val_scream = val_metrics["scream_distress_rec"]
        val_fa = val_metrics["speech_normal_fa"]

        # Select on overall quality and safety recall, while penalizing Normal speech false alarms.
        composite = 0.6 * val_macro + 0.4 * val_dist - 0.25 * val_fa

        print(
            f"Epoch {epoch:2d}/{args.epochs:2d} ({epoch_time:.1f}s) | "
            f"Loss: {epoch_loss:.4f} | Macro F1: {val_macro:.2f}% | "
            f"Distress Rec: {val_dist:.2f}% | Composite: {composite:.2f} | "
            f"UrduSpeech: {val_urdu_dist:.2f}% | UrduSER: {val_user_dist:.2f}% | "
            f"Scream: {val_scream:.2f}% | Normal FA: {val_fa:.2f}%"
        )

        history.append({
            "epoch": epoch,
            "train_loss": epoch_loss,
            "composite_score": composite,
            "metrics": val_metrics,
        })

        if composite > best_composite:
            best_composite = composite
            best_epoch = epoch
            patience_counter = 0
            head.save(str(args.output_dir / "fine_tuned_head_best.keras"))
            # Also save fine-tuned YAMNet backbone weights for proper restoration
            np.savez(
                str(args.output_dir / "fine_tuned_yamnet_weights.npz"),
                **{f"w_{i}": v.numpy() for i, v in enumerate(yamnet_trainable)},
                variable_names=np.asarray([v.name for v in yamnet_trainable], dtype=object),
            )
            print(f"  --> New best (Composite={composite:.2f}, F1={val_macro:.2f}%, DistRec={val_dist:.2f}%)")
        else:
            patience_counter += 1
            print(f"  --> No improvement ({patience_counter}/{args.patience})")

        if patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch} (best: epoch {best_epoch}).")
            break

    # Restore best checkpoint for final evaluation
    best_head_path = args.output_dir / "fine_tuned_head_best.keras"
    best_weights_path = args.output_dir / "fine_tuned_yamnet_weights.npz"
    if best_head_path.exists() and best_weights_path.exists():
        print(f"\nRestoring best checkpoint from epoch {best_epoch} for final evaluation...")
        head = tf.keras.models.load_model(str(best_head_path))
        restored = apply_finetuned_yamnet_weights(yamnet_model, best_weights_path)
        print(f"Restored {restored} fine-tuned YAMNet tensors by variable name.")

    # 8. Final Report & Comparison
    final_metrics = evaluate_model(yamnet_model, head, val_data)
    print("\n" + "=" * 75)
    print("STEP 1B FINE-TUNING RESULTS: BEFORE VS. AFTER (FOLD 2 ANCHOR)")
    print("=" * 75)
    header = f"{'Metric':<35} | {'Baseline (Frozen)':<20} | {'Fine-Tuned (E2E)':<20} | {'Delta':<10}"
    print(header)
    print("-" * len(header))

    metrics_keys = [
        ("Macro F1 (%)", "macro_f1"),
        ("Pooled Distress Recall (%)", "distress_recall"),
        ("UrduSpeech Distress Recall (%)", "urduspeech_distress_rec"),
        ("UrduSER Distress Recall (%)", "urduser_distress_rec"),
        ("AudioSet Scream Distress Rec (%)", "scream_distress_rec"),
        ("UrduSpeech Aggression Rec (%)", "urduspeech_aggr_rec"),
        ("UrduSER Aggression Rec (%)", "urduser_aggr_rec"),
        ("Normal Speech False Alarm (%)", "speech_normal_fa"),
    ]

    summary_records = []
    for label_str, k in metrics_keys:
        b = metrics_before[k]
        a = final_metrics[k]
        delta = a - b
        sign = "+" if delta >= 0 else ""
        print(f"{label_str:<35} | {b:18.2f}% | {a:18.2f}% | {sign}{delta:6.2f}%")
        summary_records.append({
            "metric": label_str,
            "baseline_frozen": b,
            "fine_tuned_e2e": a,
            "delta": delta,
        })

    # Save summary
    df_summary = pd.DataFrame(summary_records)
    summary_path = args.output_dir / "fine_tuning_summary.csv"
    df_summary.to_csv(summary_path, index=False)
    print(f"\nSaved fine-tuning summary to: {summary_path}")

    # Save detailed JSON metrics
    with open(args.output_dir / "final_evaluation.json", "w", encoding="utf-8") as f:
        json.dump({
            "baseline_frozen": metrics_before,
            "fine_tuned_e2e": final_metrics,
            "history": history,
        }, f, indent=2)


if __name__ == "__main__":
    main()
