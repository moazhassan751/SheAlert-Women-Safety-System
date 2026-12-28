# SheAlert real-phone test results

Diary: 1 file(s), 162,923 windows, 2026-12-28 00:59 to 2026-12-28 20:25, 15.23 protected hours. Acts: 23. Rules: final app v4 (27 Dec): Standard, sound 0.92 1/4 + 0.82 4/4.

## 0. Parity (can the replay be trusted?)

Replaying the app's rules gives 13 alarms; the phone logged 14; rows that differ: 1 of 162,923. Not exact: differences come from rows of another app version or from paused windows; sections 1, 3, 4 and 5 use what the phone logged, only section 2 uses the replay.

## 1. Detection on the real phone (what the phone itself did)

- Danger acts (shouts, screams, struggles, falls) that rang: **8 / 11 (73 %)**
- Acts that must not ring and rang anyway: **0 / 12 (0 %)**
- The person's own answer agrees with the diary in 23 of 23 acts.

Per act:

| scene | detail | rang (phone) |
|---|---|---|
| B | bachao | 1 / 1 (100 %) |
| B | madad karo | 1 / 1 (100 %) |
| B | choro mujhe | 1 / 1 (100 %) |
| B | angry shout | 0 / 1 (0 %) |
| B | scream | 0 / 1 (0 %) |
| N | normal talk | 0 / 1 (0 %) |
| N | loud laugh | 0 / 1 (0 %) |
| A | shout + struggle | 1 / 1 (100 %) |
| C | silent struggle | 0 / 1 (0 %) |
| B | shout standing still | 1 / 1 (100 %) |
| N | walking | 0 / 1 (0 %) |
| N | sit down hard | 0 / 1 (0 %) |
| N | stairs | 0 / 1 (0 %) |
| N | calling a name | 0 / 1 (0 %) |
| N | clapping | 0 / 1 (0 %) |
| N | loud phone call | 0 / 1 (0 %) |
| N | singing | 0 / 1 (0 %) |
| N | cough | 0 / 1 (0 %) |
| N | door knock | 0 / 1 (0 %) |
| N | children playing | 0 / 1 (0 %) |
| J | J1-J4 locked screen / wrong PIN / no answer / airplane (4 BACHAO shouts) | 1 / 1 (100 %) |
| J | J5-J12 SOS hold / siren / location / GPS off / swiped away / battery saver / restart | 1 / 1 (100 %) |
| J | J11 mic blocked + Motion only (hard long movement in pocket) | 1 / 1 (100 %) |

Danger acts per speaker:

| speaker | gender | rang (phone) |
|---|---|---|
| S1 | M | 8 / 11 (73 %) |

Danger acts per place of the phone:

| part | place | rang (phone) |
|---|---|---|
| voice | table | 3 / 5 (60 %) |
| fusion | pocket | 2 / 3 (67 %) |
| checklist | table | 2 / 2 (100 %) |
| checklist | pocket | 1 / 1 (100 %) |

## 2. Real synchronised fusion vs each sensor alone (panel point 3)

The same acts, recorded once with sound and motion together, replayed through the three systems (scene A shout + struggle, B shout, C silent struggle, D fall, N must not ring).

| system | B | N | A | C | J |
|---|---|---|---|---|---|
| Smart (sound + motion), the app | 4 / 6 (67 %) | 0 / 12 (0 %) | 1 / 1 (100 %) | 0 / 1 (0 %) | 2 / 3 (67 %) |
| sound only (0.82, 4 of 4) | 4 / 6 (67 %) | 0 / 12 (0 %) | 1 / 1 (100 %) | 0 / 1 (0 %) | 2 / 3 (67 %) |
| motion only (0.90, 2 of 3) | 0 / 6 (0 %) | 1 / 12 (8 %) | 1 / 1 (100 %) | 1 / 1 (100 %) | 2 / 3 (67 %) |

## 3. Funnel per tier (panel point 4)

Staged acts (did any window of the act pass each step?):

| scene | acts | passed_voice_check | judge_at_medium | alarm |
|---|---|---|---|---|
| B | 6 | 6 | 4 | 4 |
| N | 12 | 12 | 4 | 0 |
| A | 1 | 1 | 1 | 1 |
| C | 1 | 1 | 0 | 0 |
| J | 3 | 3 | 2 | 3 |

Everyday life (all windows outside the acts):

| step | windows | share of all |
|---|---|---|
| all 3 s sound windows (every 0.5 s) | 101367 | 100.00 % |
| passed the voice check (Tier 1) | 29333 | 28.94 % |
| judge >= medium line 0.82 | 29 | 0.03 % |
| judge >= strict line 0.92 | 0 | 0.00 % |
| alarms (checks) after the k-of-n rules | 0 | 0.00 % |

## 4. Time from the start of the act to the alarm (NFR-4)

5 caught acts: median **4.9 s**, 95th percentile 11.1 s, fastest 4.5 s. Includes the 3 s sound window and the k-of-n rule; measured from the 'NOW' on the laptop.

## 5. Everyday false alarms per protected hour (panel point 7)

Every alarm outside the acts counts as false unless the person noted a real event.

| period | protected_h | checks | checks_per_h | strong (15 s) | scream_fires_record_only | scream_fires_per_h |
|---|---|---|---|---|---|---|
| night 00:00-07:00 | 3.93 | 0 | 0.0 | 0 | 0 | 0.0 |
| day 07:00-24:00 | 10.29 | 0 | 0.0 | 0 | 0 | 0.0 |
| all | 14.22 | 0 | 0.0 | 0 | 0 | 0.0 |

## 6. Scream check (record only in v5)

Screams heard by the scream check: **1 / 1 (100 %)**; the judge rang for 0 / 1 (0 %).

Scream check fired during acts that must not ring: 0 / 12 (0 %).

## 7. Resources (panel point 6)

CPU % is of one core (100 % = one core fully busy); PSS = the app's share of RAM.

| label | samples | cpu_mean | cpu_p95 | pss_mb_mean | pss_mb_max |
|---|---|---|---|---|---|
| quiet | 29 | 16.4 | 34.7 | 230.5 | 233.2 |
| screen-off | 29 | 25.8 | 48.0 | 216.4 | 224.6 |
| talking | 29 | 40.7 | 49.6 | 229.8 | 233.4 |

Judge on the phone: 57,514 calls, 10772.1 s in total = **187 ms per call** over 20.1 protected hours (stats.json, counted since the app was installed).

Battery between marks (unplugged spans only; the whole phone, not only the app):

| from | to | hours | level | pct_per_h | note |
|---|---|---|---|---|---|
| 2026-12-28 03:30:27 | 2026-12-28 14:31:08 | 11.01 | 66 -> 13 % | 4.81 | night start: unplug now (sleeping) |
