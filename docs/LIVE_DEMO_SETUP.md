# Running the laptop live demo on another computer

`shealert_audio_pipeline/demo/live_listen.py` listens to the microphone (or a recording) and raises an alarm when it hears Distress.
It is a **demo, not a measurement**. Git does not hold the saved models, so you need two things: the code (`git pull`) and `shealert-live-demo.zip`.

## 1. Get the code

```
git pull origin audio/whisper-two-stage
```

## 2. Extract the zip at the repository root

`shealert-live-demo.zip` (about 134 MB, no audio inside). Extract it so that the folder `shealert_audio_pipeline/` in the zip merges with the one in the repository.
The big handoff zip is **not** needed to run the demo.

## 3. Install what the demo imports

Python 3.10 or newer, then, inside a virtual environment:

```
pip install -r shealert_audio_pipeline/requirements.txt
```

(`openai-whisper` and `torch` were missing from this file until 2026-12-11; that is the usual reason for "No module named 'whisper'".)

`--mic` and m4a/mp3 files also need **ffmpeg** on the PATH. Windows: `winget install Gyan.FFmpeg`, then open a new terminal.

## 4. Offline Whisper (optional, once)

```
python _live_demo/install_whisper_tiny.py
```

Without it, Whisper tiny (75 MB) is downloaded on the first run, which needs internet.

## 5. Check, then run

```
python shealert_audio_pipeline/demo/check_live_demo.py
python shealert_audio_pipeline/demo/live_listen.py --wav some_recording.wav
python shealert_audio_pipeline/demo/live_listen.py --mic
```

`check_live_demo.py` installs and downloads nothing; it lists every missing package or file. The default detector is experiment 5 on the **medium**
setting (`--budget 10`). Other detectors: `--detector mix` (experiment 6), `--detector stream` (experiment 4), `--detector two_stage` (experiment 3).
`--mic` reads the microphone through ffmpeg DirectShow, so it works on **Windows only**; elsewhere use `--wav`.

## Where the zip comes from

`python kaggle_custom/make_live_demo_zip.py` (needs the trained models on the building machine). The zip is git-ignored: never commit it.

## What a teammate who already has the project foundation needs from us

He already has the repository, the libraries of the first project and the Dec-6 handoff zip. Since then we added:

| Needed for | What | How it arrives |
|---|---|---|
| All code, results, docs | new `.py` files, JSON/CSV results, reports | `git pull origin audio/whisper-two-stage` |
| Live demo | `pip install openai-whisper torch` (new since the first project; now in `requirements.txt`) | pip |
| Live demo | the saved models + YAMNet + Whisper tiny | `shealert-live-demo.zip` (134 MB) |
| Re-running experiments 3-6 without about 2 h of rebuilding | feature caches made after the handoff zip | `shealert-experiment-caches.zip` (about 650 MB, optional; `python kaggle_custom/make_experiment_caches_zip.py`) |

Public datasets (`audio data set fyp/...`) and the custom recordings come from the first handoff zip he already has; 10 tests fail without them.
