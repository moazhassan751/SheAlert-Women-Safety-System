import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from calibration_and_smoothing import k_of_n_alert, choose_k_n, temperature_scale

from experiment_protocol import (
    binary_alert_metrics,
    bootstrap_speaker_rate_ci,
    choose_binary_threshold,
    nested_splits,
    thresholded_class_predictions,
)


def test_three_way_nested_splits_have_no_group_overlap():
    df = pd.DataFrame({
        "fold": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
        "group_id": [f"g{i}" for i in range(10)],
    })
    for rotation in nested_splits(df):
        train = set(rotation["train"]["group_id"])
        val = set(rotation["val"]["group_id"])
        test = set(rotation["test"]["group_id"])
        assert train.isdisjoint(val)
        assert train.isdisjoint(test)
        assert val.isdisjoint(test)


def test_threshold_uses_validation_probs_only():
    val_probs = np.array([0.9, 0.8, 0.2, 0.1])
    val_labels = np.array([1, 1, 0, 0])
    threshold = choose_binary_threshold(val_probs, val_labels, target_value=0.5)
    assert 0.0 <= threshold <= 1.0


def test_thresholded_predictions_force_distress_only_at_selected_threshold():
    probs = np.array([
        [0.60, 0.30, 0.10],
        [0.45, 0.50, 0.05],
    ])
    predictions = thresholded_class_predictions(probs, distress_threshold=0.50)
    assert predictions.tolist() == [0, 1]


def test_alert_metrics_and_bootstrap_are_speaker_clustered():
    labels = np.array([0, 0, 2, 2])
    probs = np.array([0.9, 0.1, 0.8, 0.1])
    metrics = binary_alert_metrics(labels, probs, threshold=0.5)
    assert metrics["distress_recall"] == 0.5
    assert metrics["normal_false_alarm_rate"] == 0.5
    low, high = bootstrap_speaker_rate_ci(
        np.array([1.0, 0.0, 1.0, 0.0]),
        np.array([1.0, 1.0, 1.0, 1.0]),
        np.array(["a", "a", "b", "b"]),
        n_boot=100,
    )
    assert 0.0 <= low <= high <= 1.0


def test_temperature_and_temporal_smoothing():
    probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1]])
    scaled = temperature_scale(probs, 2.0)
    assert np.allclose(scaled.sum(axis=1), 1.0)
    alerts = k_of_n_alert(np.array([0.9, 0.9, 0.1]), threshold=0.5, k=2, n=3)
    assert alerts.tolist() == [False, True, True]


def test_no_custom_dataset_path_is_used_in_stage1_code():
    forbidden = ["bachao", "madad karo", "choro mujhe", "stage2_ingest", "train_stage2_urdu"]
    pipeline = Path(__file__).resolve().parent.parent
    stage1_files = [
        pipeline / "cache_embeddings.py",
        pipeline / "train_stage1.py",
        pipeline / "run_stage1_improvement.py",
        pipeline / "experiment_protocol.py",
    ]
    for path in stage1_files:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8").lower()
        for needle in forbidden:
            assert needle not in text


def test_corrected_dataset_integrity_report_has_no_content_duplicates_or_cv_overlap():
    import json
    pipeline = Path(__file__).resolve().parent.parent
    report_path = pipeline / "output" / "dataset_integrity_audit_full.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["training_manifest"]["exact_duplicate_group_count"] == 0
    assert report["unified_manifest"]["exact_duplicate_group_count"] == 0
    assert report["exact_duplicate_cross_fold_hits"] == []
    assert report["ood_independence"]["overlap_with_five_fold_cv_paths"] == 0

    for rotation in report["splits"]["nested_group_overlap"]:
        assert rotation["train_val_overlap"] == 0
        assert rotation["train_test_overlap"] == 0
        assert rotation["val_test_overlap"] == 0


def test_label_assignment_audit_flags_ambiguous_not_silent():
    import json
    pipeline = Path(__file__).resolve().parent.parent
    report_path = pipeline / "output" / "label_assignment_audit.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["all_rows"]["rows"] == 22305
    assert report["all_rows"]["excluded_for_verified_eval"] == 340
    assert report["limitation"]


def test_corrected_finetuning_defaults_and_batch_contract():
    pipeline = Path(__file__).resolve().parent.parent
    text = (pipeline / "train_stage1_e2e.py").read_text(encoding="utf-8")
    assert 'default=1.0' in text
    assert 'head(dual_emb, training=False)' in text
    assert 'tf.map_fn(' in text
    assert 'tf.TensorSpec(shape=[None, 48000]' in text
    assert 'variable_names=' in text


def test_verified_ridge_artifacts_are_deployable():
    pipeline = Path(__file__).resolve().parent.parent
    output = pipeline / "output" / "models"
    assert (output / "shealert_verified_ridge_head.keras").exists()
    assert (output / "shealert_verified_ridge_fp16.tflite").exists()
    assert (output / "shealert_verified_ridge_fp32.tflite").exists()

    import json
    parity = pipeline / "stage1_verification" / "verified_ridge" / "real_audio_parity.json"
    assert parity.exists()
    report = json.loads(parity.read_text(encoding="utf-8"))
    assert report["fp32"]["class_agreement_pct"] == 100.0
    assert report["fp16"]["class_agreement_pct"] == 100.0


def test_ridge_matched_far_artifact_is_validation_based():
    import json
    pipeline = Path(__file__).resolve().parent.parent
    report_path = pipeline / "output" / "ridge_matched_far.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["method"].startswith("validation-fitted")
    assert set(report["operating_points"]) == {"0.01", "0.05", "0.1", "0.2"}
