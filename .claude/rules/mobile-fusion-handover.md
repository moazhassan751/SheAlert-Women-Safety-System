---
paths:
  - "shealert_audio_pipeline/android_handover/**"
  - "shealert_audio_pipeline/cascade/**"
  - "shealert_audio_pipeline/fusion/**"
---
# Mobile, Cascade & Fusion Efficiency Rules

- **Audio input contract:** Strictly `48,000` `float32` samples (`3.0s` @ `16 kHz` mono), peak-normalized (`x / max(|x|)` if `max > 1e-6`), matching `shealert_verified_ridge_fp16.tflite` (`6.18 MB`).
- **Battery & CPU efficiency:** Always gate YAMNet (Tier 3) behind **Tier 1 WebRTC VAD** and **Tier 2 DSP filter** (`RMS >= 1500` 16-bit units, pitch/ZCR 2-of-3 voting) so quiet/normal speech exits early.
- **Precision on continuous streams:** Pair clip probabilities with `k-of-n` temporal smoothing (`calibration_and_smoothing.py`) and **Context-Adaptive Late Fusion** (Audio + 6-axis IMU Motion Anomaly) + staged PIN cancellation before firing SOS.
- **Motion IMU discipline:** Any motion model must use **subject-disjoint** splits (`participant_id`), never random window splits.
- **Honest reporting:** Host CPU latency (`13.73 ms`) is NOT Android latency; never claim mobile battery, Android runtime ms, live SMS/Firebase, or real synchronized fusion until measured on a physical phone.
