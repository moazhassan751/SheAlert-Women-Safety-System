# SheAlert real-phone test plan (27 Dec night + 28 Dec day)

**Goal:** test the whole app on the real phone (Infinix X6878, Android 16, app **v5**) and answer every panel comment
with real-phone numbers. Everything here happens on the phone; the laptop only shows instructions and records times.

**The app stores no audio.** The score diary keeps numbers only (scores per window), so family members can take part.
Ask their permission first, and use codes (S1, S2 ...) instead of names.

---

## 1. Which test answers which panel comment

| Panel comment | Test below | Result we will report |
|---|---|---|
| Revision 1: does the audio model work? | A (voice), B (places) | % of shouts that rang, per phrase |
| Scope 2 / Revision 2: diverse people | A with **several people**, especially **women** | % rang per speaker and per gender |
| Scope 3: robust in an unseen environment | C (TV / music), H (outside, in a vehicle) | % rang in noise vs a quiet room |
| Revision 3: **real synchronised fusion** vs single sensors | D (pocket: shout + struggle, struggle, shout, walking) | Smart vs sound-only vs motion-only on the **same** real acts |
| Revision 4: what each tier rejects (funnel) | All tests + the night | windows → voice check → judge → alarm |
| Revision 6: real latency, CPU, RAM, battery | F (resources), G (battery overnight) | seconds to alarm, CPU %, MB, % battery per hour |
| Revision 7 / Scope 4: false alarms per hour | E (negatives), G (night), I (day) | checks per protected hour, each one labelled |
| NFR-13, NFR-14, NFR-24, FR-8.x | J (system checklist) | pass / fail per item |

---

## 2. Before you start (5 minutes)

1. Phone connected to the laptop with USB. SheAlert open.
2. In the app: **Mode = Smart**, **Sensitivity = Standard**, **Test mode = ON** (no real SMS), **Siren = OFF** for
   the indoor tests, **Scream check rings = OFF** (record only).
3. Tap **Start protection**. Leave it ON for the whole night and day: the diary only records while it is ON.
4. In a console in the repository folder (`F:\SheAlert-Women-Safety-System`), keep this file open.

The PIN answers every "Are you safe?" check. After you answer, the app ignores sound for 7 s: the guided test waits
for that.

---

## 3. Tonight

### A + B + C + D + E. Guided test, main tester (about 30 minutes)

```
py -3.12 shealert_audio_pipeline/analysis/phone_full_test.py --speaker S1 --gender M
```

The laptop tells you each act (6 s), then you stay quiet for 14 s, then you type what the phone did
(Enter = nothing, r = rang, s = SOS). You can unplug the USB after the first screen. Type `s` to skip an act you
cannot do (no stairs, no children).

| Part | Phone | Acts | Must ring? |
|---|---|---|---|
| A voice | table, 1–2 m | bachao, madad karo, choro mujhe, angry shout, scream | yes (scream: record only) |
| A voice | table | normal talk, loud laugh | **no** |
| B places | hand, pocket (locked), closed bag | bachao, madad karo, choro mujhe | yes |
| C noise | table, TV/music 2–3 m | TV alone 40 s | **no** |
| C noise | table | bachao, madad karo, scream over the TV | yes |
| D fusion | **pocket, locked** | shout + struggle, silent struggle, shout standing still | yes / motion only / yes |
| D fusion | pocket | walking 20 s, sit down hard, stairs 20 s | **no** |
| E negatives | table | calling a name loudly, clapping, loud phone call, singing, cough, knocking, dropping keys, children | **no** |
| fall (optional) | pocket | fall onto a **mattress only** | motion |

### A again: other people (about 5 minutes each)

Ask 2–4 family members, **women first**. Each one, with a new code:

```
py -3.12 shealert_audio_pipeline/analysis/phone_full_test.py --speaker S2 --gender F --parts voice
```

### F. Resources (15 minutes, phone on USB, protection ON)

```
py -3.12 shealert_audio_pipeline/analysis/phone_resources.py sample --label quiet --minutes 5
py -3.12 shealert_audio_pipeline/analysis/phone_resources.py sample --label talking --minutes 5
py -3.12 shealert_audio_pipeline/analysis/phone_resources.py sample --label screen-off --minutes 5
py -3.12 shealert_audio_pipeline/analysis/phone_resources.py stats
```

- **quiet:** nobody talks.
- **talking:** a normal conversation or the TV near the phone (the judge runs on every voiced window).
- **screen-off:** lock the phone and leave it.

### J. System checklist (about 30 minutes)

Write Pass or Fail, and the time.

| # | Test | How | Expected | Pass / Fail |
|---|---|---|---|---|
| J1 | Lock-screen ringing | Lock the phone, put it on the table, shout BACHAO | "Are you safe?" **rings over the lock screen** | |
| J2 | Wrong PIN | When it rings, type a wrong PIN twice, then the right one | Wrong PIN refused; right PIN stops it | |
| J3 | No answer → SOS | Let a check ring out (do not answer) | After 30 s (15 s strong): SOS screen; Activity shows "SOS (test mode)" with a map link | |
| J4 | Siren + stop | Siren ON in Settings, repeat J3 | Siren plays; **only the PIN** stops it; "I'm safe" logged | |
| J5 | Location updates | Leave the SOS running 5 min (test mode) | A new location message every 2 or 5 min in Activity | |
| J6 | SOS button | **Hold** the big SOS button on Home until it fills | SOS at once (test mode) | |
| J7 | **Real SMS** (once) | Test mode OFF, contact = a family member who knows. Hold the SOS button, then PIN | The contact gets the SOS SMS with name, time and a Google Maps link, then "I'm safe". **Test mode back ON after** | |
| J8 | Works with no internet | Airplane mode ON (Wi-Fi off), shout BACHAO | Check rings: all AI runs on the phone (NFR-19) | |
| J9 | GPS off (NFR-14) | Location OFF in quick settings, hold the SOS button (test mode) | SOS still goes out, with the last known location or "location unavailable" | |
| J10 | Mic blocked (NFR-13) | Mode = Motion only, quick settings → Microphone access OFF, silent struggle with the phone in the pocket | Motion still works (check or SOS). Then mic access ON, Mode back to Smart | |
| J11 | Swipe the app away | Recents → swipe SheAlert away, wait 1 min, shout | Protection still running (notification stays) | |
| J12 | Battery saver | Battery saver ON, wait 5 min with the screen off, shout | Still rings | |
| J13 | Phone restart | Restart the phone | Known limit: protection is **OFF** after a restart until she turns it ON (we will say this honestly) | |
| J14 | App alert (optional) | If a teammate's phone is linked: hold the SOS button (test mode OFF only if they agree) | Full-screen red alert on their phone | |
| J15 | No contacts (optional) | Only if you can re-enter the numbers: remove all contacts | Home shows a warning; SOS is logged "(no contacts)" | |

### G. The night (battery + false alarms)

1. Protection ON, Smart, Standard, Test mode ON, Siren ON (as a real user).
2. Mark the battery, **then unplug**:
   `py -3.12 shealert_audio_pipeline/analysis/phone_resources.py battery --note "unplugged for the night"`
3. Put the phone where it normally is at night. Do not use it much.
4. In the morning, plug it in and **at once** run:
   `py -3.12 shealert_audio_pipeline/analysis/phone_resources.py battery --note "morning, plugged in"`
5. If it rang in the night, write down roughly when and what was happening.

---

## 4. Tomorrow (day)

### I. Normal life (all day, phone in the pocket or bag)

Protection ON the whole time. Every time "Are you safe?" rings, write down **the time and what was happening**
(talking, TV, laughing, walking, stairs, a vehicle ...). These notes label each false alarm.

### H. Outside and in a vehicle (unseen environments), if it is safe

In 2–3 places (the yard or street outside home, a car or rickshaw with family, a shop), only where nobody will be
alarmed:
- shout BACHAO 2 times, 30 s apart, with the phone in the pocket;
- write down the **place and the time** (HH:MM) of each shout, and whether it rang.

### Battery during the day

Mark the battery each time you unplug and plug in (command in G).

---

## 5. When you are done

Connect the phone and tell me. I will:
1. pull the diaries, stats and times;
2. run `phone_full_results.py`, which writes one report with every panel point (detection per speaker and place,
   fusion vs single sensors, funnel, seconds to alarm, false alarms per hour, scream check, CPU/RAM/battery);
3. put the real-phone numbers into the guide, the slides and the SRS revision.

**Honest-claim rule:** these are tests by our team at home, on one phone. We report them as that: "real-phone tests,
N acts by K people", not as a study.
