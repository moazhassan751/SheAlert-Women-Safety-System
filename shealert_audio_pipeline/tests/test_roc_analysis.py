"""Automated Tests for SheAlert ROC & Decision Threshold Optimization Engine.

Validates:
- Threshold computation logic, TPR, FPR, Specificity, Precision, F1, and Youden's J statistic.
- TFLiteEvaluator on synthetic audio inputs.
- Evaluation subset selection logic and binary threat labeling.
"""

import pytest
import numpy as np
import pandas as pd

from analysis.roc_analysis import (
    compute_metrics_at_threshold,
    select_evaluation_subset,
    TFLiteEvaluator,
)
import config


def test_compute_metrics_at_threshold_perfect_case():
    """Verify metrics calculation when predictions perfectly separate classes."""
    y_true = np.array([1, 1, 1, 0, 0, 0])
    threat_scores = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])

    metrics = compute_metrics_at_threshold(y_true, threat_scores, threshold=0.5)

    assert metrics["tp"] == 3
    assert metrics["fp"] == 0
    assert metrics["tn"] == 3
    assert metrics["fn"] == 0
    assert metrics["tpr_sensitivity"] == 1.0
    assert metrics["fpr"] == 0.0
    assert metrics["specificity"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["f1_score"] == 1.0
    assert metrics["youden_j"] == 1.0


def test_compute_metrics_at_threshold_tradeoffs():
    """Verify sensitivity vs specificity shift when moving threshold."""
    y_true = np.array([1, 1, 0, 0])
    threat_scores = np.array([0.7, 0.4, 0.6, 0.2])

    # Low threshold (Aggressive mode: high sensitivity)
    m_low = compute_metrics_at_threshold(y_true, threat_scores, threshold=0.35)
    # High threshold (Safe mode: high specificity)
    m_high = compute_metrics_at_threshold(y_true, threat_scores, threshold=0.65)

    assert m_low["tpr_sensitivity"] >= m_high["tpr_sensitivity"]
    assert m_high["specificity"] >= m_low["specificity"]


def test_select_evaluation_subset_labeling():
    """Verify mapping of Distress and Aggression to Threat=1, Normal to Threat=0."""
    sample_df = pd.DataFrame({
        "filepath": ["p1.wav", "p2.wav", "p3.wav", "p4.wav"],
        "label": ["Distress", "Aggression", "Normal", "Distress"],
        "source_dataset": ["realworld_urdu", "realworld_urdu", "realworld_urdu", "realworld_urdu"],
        "fold": [0, 1, 2, "ood"],
    })

    subset = select_evaluation_subset(sample_df, target="realworld_urdu", max_samples=10)
    assert len(subset) == 4
    assert list(subset["is_threat"]) == [1, 1, 0, 1]


def test_tflite_evaluator_synthetic_audio():
    """Verify TFLiteEvaluator produces valid 3-class probability distributions."""
    tflite_path = config.OUTPUT_DIR / "models" / "stage1_e2e_raw_fp16.tflite"
    if not tflite_path.exists():
        pytest.skip("TFLite model not found.")

    evaluator = TFLiteEvaluator(tflite_path)
    dummy_wav = np.random.normal(0, 0.05, 48000).astype(np.float32)
    probs = evaluator.predict(dummy_wav)

    assert probs.shape == (3,)
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)
    assert np.isclose(np.sum(probs), 1.0, atol=1e-4)
