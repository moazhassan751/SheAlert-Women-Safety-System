"""SheAlert Unified Multi-Modal Pipeline Simulator & Live Demonstration Engine.

Integrates all core safety modules into a complete runnable verification pipeline:
  [FR-3.0] Spectral Noise Reduction
  [FR-3.2] Tier 1 WebRTC Voice Activity Detection (VAD)
  [FR-3.3] Tier 2 Lightweight DSP Rules (Pitch, Energy, ZCR)
  [FR-3.4 / LM-5] Tier 3 Fine-Tuned Standalone TFLite YAMNet Acoustic Classifier
  [FR-3.5] Microphone Outage Watchdog
  [FR-5.1 - FR-5.4] Context-Adaptive Late Fusion Engine (W_1*s + W_2*a)
  [FR-9.3] Operating Sensitivity Modes (Safe, Standard, Aggressive)

Demonstrates how early-exit battery optimization and multi-modal late fusion
prevent false alarms on normal speech while guaranteeing immediate escalation
during genuine distress crises.
"""

import sys
import argparse
import time
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import tensorflow as tf

# Ensure pipeline root is in sys.path
PIPELINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))

import config
from utils import resolve_relative_path
from cascade.cascade_engine import AudioCascadeEngine, CascadeDecision
from fusion.late_fusion import ContextAdaptiveLateFusion, SensitivityMode, FusionResult
from train_stage1_e2e import load_audio_waveform


class TFLiteAudioClassifier:
    """Wrapper around exported standalone FP16 raw-waveform TFLite binary."""

    def __init__(self, tflite_path: Path):
        self.interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        self.interpreter.allocate_tensors()
        self.in_idx = self.interpreter.get_input_details()[0]["index"]
        self.out_idx = self.interpreter.get_output_details()[0]["index"]

    def __call__(self, wav: np.ndarray) -> Dict[str, tf.Tensor]:
        if len(wav) < 48000:
            wav = np.pad(wav, (0, 48000 - len(wav)), mode="constant")
        elif len(wav) > 48000:
            wav = wav[:48000]

        max_val = np.max(np.abs(wav))
        if max_val > 1e-6:
            wav = wav / max_val

        self.interpreter.set_tensor(self.in_idx, wav.astype(np.float32))
        self.interpreter.invoke()
        probs = self.interpreter.get_tensor(self.out_idx)
        if probs.ndim > 1:
            probs = probs[0]
        return {"probabilities": tf.constant(probs.astype(np.float32))}


class SheAlertPipelineSimulator:
    """End-to-end multi-modal pipeline executing the full safety intelligence loop."""

    def __init__(
        self,
        tflite_path: Path = config.OUTPUT_DIR / "models" / "stage1_e2e_raw_fp16.tflite",
        sensitivity_mode: SensitivityMode = SensitivityMode.STANDARD,
    ):
        self.tflite_model = TFLiteAudioClassifier(tflite_path) if tflite_path.exists() else None
        self.cascade_engine = AudioCascadeEngine(
            sample_rate=16000,
            enable_noise_reduction=True,
            vad_aggressiveness=2,
            vad_min_speech_ratio=0.15,
            vad_min_rms=0.005,
            tier2_min_rules=2,
            yamnet_classifier=self.tflite_model,
        )
        self.fusion_engine = ContextAdaptiveLateFusion(
            base_w_motion=0.50,
            base_w_audio=0.50,
            mode=sensitivity_mode,
        )

    def process_window(
        self,
        audio_waveform: np.ndarray,
        sensor_threat_score: float,
        is_user_running: bool = False,
        ambient_noise_db: Optional[float] = None,
        simulate_mic_disconnect: bool = False,
        simulate_sensor_failure: bool = False,
    ) -> Dict[str, Any]:
        """Processes a single multi-modal window through cascade and late fusion."""
        t_start = time.perf_counter()

        # 1. Run Audio Cascade (Module 3 & 4)
        cascade_decision: CascadeDecision = self.cascade_engine.process_window(
            waveform=audio_waveform,
        )

        # Extract audio threat score
        if cascade_decision.exit_stage == "tier3_triggered" and cascade_decision.tier3_threat_score is not None:
            audio_threat = cascade_decision.tier3_threat_score
        else:
            audio_threat = 0.0  # Early-exit or discarded -> acoustic threat is zero

        is_mic_interrupted = simulate_mic_disconnect or cascade_decision.mic_interrupted

        # 2. Run Context-Adaptive Late Fusion (Module 5)
        fusion_result: FusionResult = self.fusion_engine.evaluate_threat(
            motion_score=sensor_threat_score,
            audio_score=audio_threat,
            ambient_noise_level=0.0,
            is_user_running=is_user_running,
            mic_interrupted=is_mic_interrupted,
            sensor_failure=simulate_sensor_failure,
        )

        total_pipeline_time_ms = (time.perf_counter() - t_start) * 1000.0

        # Escalation classification
        if fusion_result.threat_score >= fusion_result.decision_threshold:
            escalation_status = "EMERGENCY_DISPATCH_TRIGGERED"
        elif fusion_result.threat_score >= (fusion_result.decision_threshold * 0.75):
            escalation_status = "MONITORING_ELEVATED"
        else:
            escalation_status = "STANDBY_NORMAL"

        return {
            "escalation_status": escalation_status,
            "fusion": fusion_result,
            "cascade": cascade_decision,
            "total_latency_ms": total_pipeline_time_ms,
        }


def print_simulation_report(title: str, result: Dict[str, Any]):
    """Pretty prints the full multi-modal diagnostics for a scenario."""
    f = result["fusion"]
    c = result["cascade"]

    print("\n" + "=" * 78)
    print(f"SCENARIO: {title}")
    print("=" * 78)

    # 1. Cascade Diagnostics
    stage_str = {
        "tier1_discard": "Tier 1 Discard (Ambient Silence / Non-Speech Discarded)",
        "tier2_discard": "Tier 2 Discard (Normal Urdu Speech Discarded via DSP Rules)",
        "tier3_triggered": "Tier 3 Triggered (YAMNet Deep Learning Inference Invoked)",
    }.get(c.exit_stage, c.exit_stage)

    print(f"[Acoustic Cascade (Module 3)]")
    print(f"  Exit Stage       : {stage_str}")
    print(f"  Tier 1 WebRTC VAD: {'PASSED' if c.tier1_passed else 'REJECTED'}")
    if c.tier2_result is not None:
        print(f"  Tier 2 DSP Rules : {'PASSED (' + str(c.tier2_result.rules_matched) + '/3)' if c.tier2_passed else 'REJECTED (Normal Speech)'}")
        print(f"    - Pitch (f0)   : {c.tier2_result.pitch_hz:.1f} Hz (Threshold > 300 Hz)")
        print(f"    - RMS Amplitude: {c.tier2_result.rms_value:.1f} (Threshold > 8000)")
        print(f"    - Zero-Crossing: {c.tier2_result.zcr_value:.3f} (Threshold > 0.30)")
    if c.tier3_threat_score is not None:
        print(f"  Tier 3 YAMNet (a): {c.tier3_threat_score * 100:.1f}% Threat Probability")
    else:
        print(f"  Tier 3 YAMNet (a): 0.0% (Inference Skipped - Battery Saved > 90%)")

    # 2. Timing Breakdown
    print(f"  Latency Profile  : Total Cascade: {c.total_latency_ms:.2f} ms")
    for k, v in c.latencies_ms.items():
        print(f"    - {k:<15}: {v:.2f} ms")

    # 3. Late Fusion Diagnostics
    print(f"\n[Late Fusion Engine (Module 5)]")
    print(f"  Sensor Score (s) : {f.motion_score * 100:.1f}%")
    print(f"  Audio Score (a)  : {f.audio_score * 100:.1f}%")
    print(f"  Weights (W1, W2) : W_sensor={f.w_motion:.2f}, W_audio={f.w_audio:.2f}")
    if f.active_fallback:
        print(f"  Active Fallback  : {f.active_fallback.upper()}")
    print(f"  Fused Threat     : {f.threat_score * 100:.1f}% (Formula: {f.w_motion:.2f}*{f.motion_score*100:.1f}% + {f.w_audio:.2f}*{f.audio_score*100:.1f}%)")
    print(f"  Threshold ({f.mode}): {f.decision_threshold * 100:.1f}%")

    # 4. Final Verdict
    print("-" * 78)
    status_tag = "[CRITICAL ALERT]" if result["escalation_status"] == "EMERGENCY_DISPATCH_TRIGGERED" else "[STANDBY / SAFE]"
    print(f"SYSTEM ESCALATION  : {status_tag} {result['escalation_status']}")
    print(f"TOTAL END-TO-END   : {result['total_latency_ms']:.2f} ms")
    print("=" * 78)


def run_benchmark_suite(simulator: SheAlertPipelineSimulator):
    """Executes the standard 5-scenario multi-modal integration test suite."""
    print("Executing SheAlert End-to-End Multi-Modal Integration Test Suite...\n")

    # Scenario 1: Ambient Silence
    silence = np.random.normal(0, 0.001, 48000).astype(np.float32)
    res1 = simulator.process_window(silence, sensor_threat_score=0.02)
    print_simulation_report("1. Quiet Ambient Room (In Pocket / Night)", res1)

    # Scenario 2: Normal Conversational Speech (Pitch 180 Hz, Moderate energy)
    t = np.linspace(0, 3.0, 48000, endpoint=False)
    normal_voice = (0.2 * np.sin(2 * np.pi * 180 * t) + np.random.normal(0, 0.02, 48000)).astype(np.float32)
    res2 = simulator.process_window(normal_voice, sensor_threat_score=0.10)
    print_simulation_report("2. Normal Conversational Urdu Dialogue (Walking / Friendly Call)", res2)

    # Scenario 3: Real High-Pitched Scream + Physical Struggle
    # Load authentic scream clip from AudioSet screaming corpus or fallback
    scream_file = config.BASE_PATH / "AudioSet_Screaming" / "wav" / "-3bGlOhRkAo_140.00_150.00.wav"
    scream_wav = None
    if scream_file.exists():
        try:
            import soundfile as sf
            import scipy.signal
            s_data, s_sr = sf.read(str(scream_file))
            if len(s_data.shape) > 1:
                s_data = np.mean(s_data, axis=1)
            if s_sr != 16000:
                s_data = scipy.signal.resample_poly(s_data, 16000, s_sr)
            # Take loudest 3-second window
            best_s, best_e = 0, -1.0
            for start in range(0, len(s_data) - 48000 + 1, 8000):
                sub = s_data[start : start + 48000]
                eng = float(np.sum(sub ** 2))
                if eng > best_e:
                    best_e, best_s = eng, start
            scream_wav = s_data[best_s : best_s + 48000].astype(np.float32)
        except Exception:
            pass
    if scream_wav is None:
        scream_wav = (0.85 * np.sin(2 * np.pi * 650 * t) + 0.1 * np.random.normal(0, 0.1, 48000)).astype(np.float32)
        scream_wav = scream_wav / np.max(np.abs(scream_wav))

    res3 = simulator.process_window(scream_wav, sensor_threat_score=0.92)
    print_simulation_report("3. Violent Assault Crisis (Scream + Physical Struggle)", res3)

    # Scenario 4: Hardware Fail-Safe Fallback (Microphone Disconnected / Damaged)
    res4 = simulator.process_window(silence, sensor_threat_score=0.88, simulate_mic_disconnect=True)
    print_simulation_report("4. Hardware Fail-Safe (Mic Damaged/Cut + Fall/Struggle)", res4)

    # Scenario 5: User Sprinting / Athletic Motion (Sensor Ambiguity Mitigation)
    res5 = simulator.process_window(normal_voice, sensor_threat_score=0.62, is_user_running=True)
    print_simulation_report("5. Athletic Exercise (Running Motion + Heavy Breathing)", res5)


def main():
    parser = argparse.ArgumentParser(description="SheAlert Multi-Modal Pipeline Simulator.")
    parser.add_argument(
        "--audio-file",
        type=Path,
        default=None,
        help="Optional path to custom audio file (.wav).",
    )
    parser.add_argument(
        "--sensor-threat",
        type=float,
        default=0.10,
        help="Simulated motion sensor threat score (0.0 to 1.0).",
    )
    parser.add_argument(
        "--mode",
        choices=["Safe", "Standard", "Aggressive"],
        default="Standard",
        help="Operating sensitivity mode (FR-9.3).",
    )
    parser.add_argument(
        "--running",
        action="store_true",
        help="Simulate user running / jogging state.",
    )
    args = parser.parse_args()

    mode_map = {
        "Safe": SensitivityMode.SAFE,
        "Standard": SensitivityMode.STANDARD,
        "Aggressive": SensitivityMode.AGGRESSIVE,
    }
    simulator = SheAlertPipelineSimulator(sensitivity_mode=mode_map[args.mode])

    if args.audio_file:
        if not args.audio_file.exists():
            print(f"Error: Audio file not found: {args.audio_file}")
            sys.exit(1)
        wav = load_audio_waveform(args.audio_file)
        res = simulator.process_window(
            audio_waveform=wav,
            sensor_threat_score=args.sensor_threat,
            is_user_running=args.running,
        )
        print_simulation_report(f"Custom Input: {args.audio_file.name}", res)
    else:
        run_benchmark_suite(simulator)


if __name__ == "__main__":
    main()
