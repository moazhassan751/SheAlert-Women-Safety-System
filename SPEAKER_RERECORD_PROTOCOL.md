# Re-recording protocol ("re-recorded test")

**What this is:** we play about 60 frozen test clips through a speaker and record them with the demo phone. This tells us how the model copes with a real phone microphone, real distance and a real room, using known labels.

**What it is not:** a live-device test. The clips are still studio-style recordings of read phrases, and the playback speaker colours the sound. Report it as **"re-recorded test"**. Never train or tune on these recordings.

## 1. Make the playlist (once)

```
py -3.12 shealert_audio_pipeline/custom/rerecord_score.py --custom-root "audio data set fyp/custom dataset/dataset_fyp" --make-playlist rerecord_playlist
```

- This writes 60 WAVs to `rerecord_playlist/`: 20 Distress, 20 Aggression and 20 Normal, spread round-robin over the 14 test speakers. Each WAV has 2 s of silence before and after the clip.
- It also writes `playlist.csv`, which lists the play order and the original file name for each WAV.
- Do not edit or re-order the files.

## 2. Equipment and setup

- **Phone:** the demo phone, using the same recording app path as the SheAlert app (16 kHz mono if possible; otherwise any WAV, which the scorer resamples). Turn off "noise suppression" or "voice focus" settings if the app exposes them, and write down what was on.
- **Speaker:** a laptop or Bluetooth speaker. Set the volume so that normal speech sounds natural at 0.5 m, then keep the volume fixed for the whole session.
- **Positions:** speaker and phone at the same height (table). Measure the distance with a tape.

## 3. Conditions (4 passes of the same 60 clips)

| Pass | Distance | Background | Condition tag |
|---|---|---|---|
| 1 | 0.5 m | quiet room (fan off, door closed) | `0.5m_quiet` |
| 2 | 2.5 m | quiet room | `2.5m_quiet` |
| 3 | 0.5 m | fan on, or TV at talk volume about 2 m away | `0.5m_fan` or `0.5m_tv` |
| 4 | 2.5 m | same fan or TV | `2.5m_fan` or `2.5m_tv` |

For each pass, also record 2 minutes of the background alone (`background_<tag>.wav`). It is used only to describe the noise level, never for scoring.

## 4. Naming (required by the scorer)

`<original_stem>__<distance>_<condition>.wav`, for example `SHEA_F018_D_BCH_R01_E01__2.5m_fan.wav`.

- The simplest way is to record each pass as one long file and cut it with the play order from `playlist.csv`.
- Cutting is fine at ±1 s: the scorer slides windows over each file.

## 5. Score

```
py -3.12 shealert_audio_pipeline/custom/rerecord_score.py --custom-root "audio data set fyp/custom dataset/dataset_fyp" \
    --recordings rerecorded_wavs --experiments-dir <results_phase4> --candidate custom_only --out-dir shealert_audio_pipeline/output/rerecorded_test
```

The scorer reports accuracy, macro-F1, Distress alert recall and Normal false alerts for each distance × condition, with and without Tier 2. With 60 clips per pass, a 95 % interval is about ±12 points, so report the numbers with that caveat.

## 6. Log sheet (fill in for every pass)

- date and room;
- phone model and app;
- noise-suppression setting;
- speaker model and volume step;
- measured distance;
- background source;
- dB meter reading if available;
- anything that went wrong (a clip played twice, a notification sound, …).
