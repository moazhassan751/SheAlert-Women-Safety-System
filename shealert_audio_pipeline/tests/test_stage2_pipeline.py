"""Automated Unit Tests for Stage 2 Ingestion, Augmentation, and 5-Fold Cross-Validation.

Validates:
- stage2_ingest_and_qc.py: Keyword inferencing, Cohen's Kappa computation, standardization logic.
- train_stage2_urdu.py: Section 9.3 audio augmentation engine, synthetic dry-run data generation.
- run_5fold_cv.py: 5-fold aggregation and markdown table generation.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path

from stage2_ingest_and_qc import (
    infer_label_from_path,
    compute_inter_annotator_agreement,
)
from train_stage2_urdu import (
    augment_waveform,
    generate_synthetic_stage2_data,
    dual_pool_embeddings,
)
from run_5fold_cv import (
    generate_cv_summary,
    format_markdown_table,
)
import tensorflow as tf


def test_stage2_label_inference():
    """Verify keyword mapping for Urdu distress, aggression, and normal speech."""
    p_distress = Path("recordings/VOL01_ENV1_bachao_take1.wav")
    p_aggression = Path("recordings/VOL02_ENV2_threat_shout.wav")
    p_normal = Path("recordings/VOL03_ENV3_casual_talk.wav")

    assert infer_label_from_path(p_distress) == "Distress"
    assert infer_label_from_path(p_aggression) == "Aggression"
    assert infer_label_from_path(p_normal) == "Normal"


def test_cohen_kappa_agreement_calculation():
    """Verify Cohen's Kappa score computation and threshold check."""
    # Perfect agreement
    df_perfect = pd.DataFrame({
        "annotator_1": ["Distress", "Aggression", "Normal", "Distress", "Aggression"],
        "annotator_2": ["Distress", "Aggression", "Normal", "Distress", "Aggression"],
    })
    res_perfect = compute_inter_annotator_agreement(df_perfect)
    assert res_perfect["status"] == "computed"
    assert res_perfect["cohen_kappa"] == 1.0
    assert res_perfect["target_satisfied"] is True

    # Imperfect agreement
    df_imperfect = pd.DataFrame({
        "annotator_1": ["Distress", "Aggression", "Normal", "Distress", "Aggression", "Normal"],
        "annotator_2": ["Distress", "Normal", "Normal", "Distress", "Aggression", "Distress"],
    })
    res_imperfect = compute_inter_annotator_agreement(df_imperfect)
    assert res_imperfect["status"] == "computed"
    assert res_imperfect["cohen_kappa"] < 1.0


def test_audio_augmentation_engine():
    """Verify that audio augmentation produces valid float32 waveforms of identical length."""
    orig_wav = np.random.normal(0, 0.1, 48000).astype(np.float32)
    aug_wav = augment_waveform(orig_wav, sr=16000)

    assert aug_wav.shape == (48000,)
    assert aug_wav.dtype == np.float32
    assert not np.isnan(aug_wav).any()
    assert np.max(np.abs(aug_wav)) <= 1.0


def test_synthetic_stage2_generator():
    """Verify synthetic audio window generation for pipeline dry runs."""
    wavs, labels = generate_synthetic_stage2_data(num_samples=9)
    assert wavs.shape == (9, 48000)
    assert labels.shape == (9,)
    assert set(labels) == {0, 1, 2}


def test_dual_pool_embeddings_tensor():
    """Verify dual pooling produces concatenated mean and max pooled 2048-dim tensor."""
    # YAMNet outputs (N_patches, 1024)
    dummy_embs = tf.random.normal((5, 1024))
    pooled = dual_pool_embeddings(dummy_embs)
    assert pooled.shape == (1, 2048)


def test_5fold_cv_aggregation_and_formatting():
    """Verify 5-fold metric aggregation and markdown table formatting."""
    records = [
        {
            "fold": "0",
            "macro_f1": 45.0,
            "distress_recall": 55.0,
            "aggression_recall": 36.0,
            "normal_recall": 46.0,
            "urduspeech_distress_rec": 70.0,
            "urduser_distress_rec": 75.0,
            "scream_distress_rec": 95.0,
        },
        {
            "fold": "1",
            "macro_f1": 46.0,
            "distress_recall": 57.0,
            "aggression_recall": 38.0,
            "normal_recall": 48.0,
            "urduspeech_distress_rec": 72.0,
            "urduser_distress_rec": 78.0,
            "scream_distress_rec": 96.0,
        },
    ]

    summary = generate_cv_summary(records)
    assert summary["aggregate_statistics"]["macro_f1"]["mean"] == 45.5
    assert summary["aggregate_statistics"]["distress_recall"]["mean"] == 56.0

    table_md = format_markdown_table(summary)
    assert "Fold 0" in table_md
    assert "Fold 1" in table_md
    assert "Mean +- Std" in table_md
