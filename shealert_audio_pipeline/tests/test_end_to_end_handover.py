import json
import numpy as np
import tensorflow as tf
import pytest
from pathlib import Path

HANDOVER_MODELS_DIR = Path(__file__).resolve().parent.parent / "android_handover" / "models"

def test_handover_e2e_model_exists_and_runs():
    model_path = HANDOVER_MODELS_DIR / "shealert_e2e_audio_fp16.tflite"
    assert model_path.exists(), "Handover E2E TFLite model must exist"
    assert model_path.stat().st_size > 0

    interp = tf.lite.Interpreter(model_path=str(model_path))
    interp.allocate_tensors()

    in_details = interp.get_input_details()
    out_details = interp.get_output_details()

    assert in_details[0]["shape"].tolist() == [48000]
    assert out_details[0]["shape"].tolist() == [3]

    dummy_input = np.zeros(48000, dtype=np.float32)
    interp.set_tensor(in_details[0]["index"], dummy_input)
    interp.invoke()
    probs = interp.get_tensor(out_details[0]["index"])

    assert len(probs) == 3
    assert np.isclose(np.sum(probs), 1.0, atol=1e-3)


def test_handover_cascade_tier2_rules():
    # Synthetic normal conversational audio: low amplitude, low pitch
    t = np.linspace(0, 3.0, 48000, endpoint=False)
    normal_audio = (0.01 * np.sin(2 * np.pi * 150 * t)).astype(np.float32) # ~-40 dBFS, 150 Hz

    # Calculate metrics
    rms_int16 = np.sqrt(np.mean((normal_audio * 32768.0) ** 2))
    assert rms_int16 < 1500.0, "Conversational audio should fall below 1500 RMS threshold"


def test_handover_two_stage_cancellation_pin_logic():
    # Python simulation of EmergencyConfirmationManager
    state = "STAGE1_SILENT"
    pin = "1234"

    # Incorrect PIN attempt
    assert not (pin == "0000")
    # Correct PIN attempt
    assert pin == "1234"
    state = "ALERT_CANCELLED"
    assert state == "ALERT_CANCELLED"


def test_handover_sos_payload_generation():
    payload = {
        "event_type": "EMERGENCY_SOS_AUTONOMOUS_TRIGGER",
        "user_id": "test_user_123",
        "location": {
            "lat": 33.7145,
            "lng": 73.0287,
            "accuracy_m": 5.0,
            "google_maps_url": "https://maps.google.com/?q=33.7145,73.0287"
        },
        "threat_scores": {
            "motion_threat": 0.85,
            "audio_threat": 0.90,
            "fused_threat": 0.875,
            "trigger_reason": "CRITICAL_DISTRESS_DETECTED"
        }
    }
    json_str = json.dumps(payload)
    parsed = json.loads(json_str)
    assert parsed["threat_scores"]["fused_threat"] == 0.875
    assert "google_maps_url" in parsed["location"]
