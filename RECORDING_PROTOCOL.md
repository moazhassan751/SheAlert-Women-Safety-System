# Live-device recording protocol (final submission only)

**Purpose:** the first honest measurement of live-device performance. Until this set is recorded and scored, no live-device number may be claimed. The 60% report states "live-device: next phase".

## Content

- **Normal life:** 30–60 minutes of normal Urdu daily life, with consent from everyone recorded. Include:
  - conversation, phone calls, TV, market and street noise;
  - kitchen, transport and laughter;
  - raised but non-threatening voices (arguing about cricket, calling someone across a room).

  This part defines false alarms per hour.
- **Alarm phrases:** 30–50 phrases ("bachao", "madad karo", "choro mujhe", "help", screams, plus aggressive shouting). Use speakers who are NOT in the custom dataset (no overlap with its 72 speakers).
- **Environments:** at least 3 (indoor quiet, indoor with TV or fan, outdoor street or transport).
- **Distances:** at least 2 (phone in hand about 0.3 m; phone in a bag or pocket, or about 2 m on a table).

## Rules

- This set is kept **out of training and tuning entirely**. The model, temperature, thresholds and k-of-n are frozen before the first file is scored.
- Record with the SheAlert app itself (same audio path, 16 kHz mono) on the demo phone.
- **Metadata per file:** speaker id, consent id, environment, distance, phone placement, start time; plus the time spans of each alarm phrase (label with Audacity labels or a CSV `file,start_s,end_s,label`).
- **Scoring:** stream mode with the same pipeline as `custom/stream_sim.py`. Report:
  - Distress event recall;
  - false alarms per hour on the Normal-life hours, with a Poisson 95% CI;
  - per-environment and per-distance breakdowns.
- **Privacy:** store raw recordings off-repo. Commit only derived metrics.
