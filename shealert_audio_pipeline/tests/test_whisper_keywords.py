"""Task 2b (Whisper keyword check): the keyword rule and the matched-false-positive comparisons."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

ALARM_FORMS = ["Help! Help!", "help me please", "Madad Karo", "madat karo", "Bachao!", "bachaao", "Choro mujhe", "chhodo mujhe",
               "مدد کرو مدد کرو", "بچاؤ", "بچا ہو بچا ہو", "چھوڑو مجھے", "ہیلپ", "बचाओ", "मदद करो", "छोड़ो मुझे", "छोडो", "हेल्प"]
# every scripted Normal / Aggression sentence of the custom dataset (SheAlert_Dataset_Metadata.csv)
OTHER_PHRASES = ["Aap ka aaj ka din kaisa guzra?", "Aap ki class kis waqt hai?", "Aap ko khaane mein kya pasand hai?",
                 "Aaj mausam kaisa hai?", "Aap ne pichle hafte kya kharida?", "Aap university kaise aate hain?",
                 "Fursat mein aap kya karna pasand karte hain?", "Aap apne doston ke sath kya karte hain?",
                 "Aap ka favourite subject kya hai?", "Chup ho jao, warna theek nahi hoga", "Tumhe pata nahi main kya kar sakta hoon",
                 "Zyada mat bolo, chalo mere sath", "Shor mat karo", "Ab bhaagne ki koshish mat karna", "Jo kaha hai wohi karo",
                 "Khabardar, ek qadam bhi mat uthana", "Yeh aakhri baar keh raha hoon", "Tumhe samajh nahi aa rahi?",
                 "اب بھاگنے کی کوشش مت کرنا", "آج موسم کیسا ہے", "बच्चा", "bachcha", ""]


@pytest.mark.parametrize("text", ALARM_FORMS)
def test_keyword_rule_finds_every_alarm_word_form(text):
    from custom.whisper_keywords import has_keyword

    assert has_keyword(text)


@pytest.mark.parametrize("text", OTHER_PHRASES)
def test_keyword_rule_ignores_the_normal_and_aggressive_sentences(text):
    from custom.whisper_keywords import has_keyword

    assert not has_keyword(text)


def test_thresholds_never_exceed_the_false_positive_budget():
    from custom.whisper_keywords import threshold_for_count, threshold_for_fp

    rng = np.random.default_rng(0)
    p = rng.uniform(size=500).round(2)  # ties on purpose
    neg = rng.uniform(size=500) < 0.6
    for rate in (0.0, 0.01, 0.05, 0.3):
        assert (p[neg] > threshold_for_fp(p, neg, rate)).sum() <= np.floor(rate * neg.sum())
    assert threshold_for_count(p, neg, -1) == np.inf


def test_keyword_or_model_stays_within_five_percent_false_positives():
    from custom.whisper_keywords import compare

    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, size=600)
    p = np.clip(0.6 * (y == 0) + rng.normal(0.2, 0.2, size=600), 0, 1)
    kw = ((y == 0) & (rng.uniform(size=600) < 0.5)) | ((y != 0) & (rng.uniform(size=600) < 0.02))
    speakers = np.array([f"S{i % 40}" for i in range(600)])
    out = compare(y, kw, p, speakers)
    budget_pct = 100 * np.floor(0.05 * (y != 0).sum()) / (y != 0).sum()
    rounding = 0.005  # rates() reports percentages rounded to 2 decimals
    assert out["B_feasible"] and out["B_keyword_or_model"]["false_positive_pct"] <= budget_pct + rounding
    assert out["B_model_at_5pct"]["false_positive_pct"] <= budget_pct + rounding
    assert out["A_model_at_keyword_fp"]["false_positive_pct"] <= out["keyword"]["false_positive_pct"] + rounding


def test_paired_recall_difference_of_identical_flags_is_zero():
    from custom.whisper_keywords import paired_recall_diff

    y = np.array([0, 0, 0, 1, 2, 0]); f = np.array([1, 0, 1, 0, 1, 1], bool)
    r = paired_recall_diff(f, f, y, np.array(["a", "a", "b", "b", "c", "c"]), n_boot=50)
    assert r["diff_pct_points"] == 0.0 and r["ci95"] == [0.0, 0.0]
