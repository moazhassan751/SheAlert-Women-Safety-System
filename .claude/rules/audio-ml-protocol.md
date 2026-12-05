---
paths:
  - "shealert_audio_pipeline/**/*.py"
---
# Audio & ML Experiment Rules (Loaded only when editing Python pipeline files)

## Evaluation Discipline (Non-Negotiable)
- **Split & rotation:** 5-fold nested 3-way rotation (`val = (t+1)%5`, `train = remaining 3`, `test = t`) over `verified_splits.csv` (`21,889` CV clips; 340 quarantined UrduSpeech excluded; `0` speaker/byte-duplicate leakage). RealWorld-Urdu (`76` clips, 0 Distress) is OOD holdout only.
- **Validation-only fitting:** StandardScaler, temperature scaling, hyperparameters, and Normal-FAR thresholds (`1%`, `5%`, `10%`, `20%`) MUST fit on train/val folds only — evaluate test fold once.
- **No wasted retries:** Do not re-run rejected Stage 1 ideas (fine-tuning `layer13/14`, naive 0–20 dB noise caching, focal loss, inverse-frequency source weighting, dist-weight `1.3`).
- **Highest-leverage accuracy upgrades:**
  1. Export **Ensemble E2** (`Ridge R0 + MLP M0`, `75.05%` F1) sharing **one** frozen YAMNet forward pass before adding heavy models.
  2. Use **Stage 2** (`stage2_ingest_and_qc.py`) only for real consented Pakistani/Urdu assault phrases (*"bachao"*, *"madad karo"*, *"choro mujhe"*) rather than adding generic foreign studio datasets.
  3. Any new TFLite export MUST pass FP32 + FP16 parity on real Fold 2 clips (`100%` class agreement check).
