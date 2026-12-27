package com.shealert.app

/**
 * Operating points. Audio: experiment 5's points, fitted on its validation streams
 * (shealert_audio_pipeline/output/stream_boost/stream_boost_validation.json, candidate nb05+extra+hard|ens|e10|m3).
 * Motion and fusion: chosen on validation by shealert_audio_pipeline/fusion/fusion_study.py
 * (output/fusion_study/fusion_val_choices.csv). All of them come from SIMULATED streams, not from phone tests.
 */
object Config {
    /**
     * Scream check (27 Dec 2026): chosen on the selection half of analysis/scream_check.py by the rule declared there
     * (most screams with negatives <= 1 %, own Urdu talk 0, laughter <= 2 %); judged once on the report half: PASS.
     * Record-only unless Settings.screamRings is on; then a scream asks "Are you safe?" (30 s, not a strong sign).
     */
    val SCREAM_POINT = AudioPoint(0.45, 2, 4)
    const val SCREAM_REFRACTORY_S = 30.0

    /** Audio points keyed by the false-alarm budget (per hour) they were fitted for. */
    val AUDIO = mapOf(
        0.5 to AudioPoint(0.8377, 1, 4),
        1.0 to AudioPoint(0.7351, 3, 4),
        2.0 to AudioPoint(0.7351, 3, 4),
        5.0 to AudioPoint(0.6833, 3, 4),
        10.0 to AudioPoint(0.7351, 1, 4),
        30.0 to AudioPoint(0.6004, 1, 4),
    )

    /**
     * Sound points re-set on the real phone (2026-12-26, Infinix X6878; shealert_audio_pipeline/analysis/
     * replay_score_diary.py on the score diary). The simulated points above ((0.8377, 1 of 4) and (0.7351, 3 of 4))
     * gave 1.88 "Are you safe?" checks per hour in 7 h of ordinary life (22 Dec, every one started by background
     * sound: traffic, vehicle, people). Replayed on the same diary, these give 0.25 per hour, and on the 26 Dec shout
     * test they still catch all 9 shouted words (hand, table, pocket), 1 of 3 screams (same as before) and no normal
     * talk; they miss 1 more of 20 quiet laptop-played clips (10 vs 11) and of 20 frozen test-fold clips (5 vs 6).
     * Chosen on that one day, so the real rate is checked on new days before it is trusted.
     *
     * 27 Dec 00:15: strict line raised from 0.88 to 0.92 (same 1 of 4). On the new 26-27 Dec diary (5.37 h of
     * ordinary life, not used before) the 0.88 line gave 5 checks (0.93/h), all of them single "strong sign" bursts of
     * loud voice (name-calling, a laugh with talk, an unknown 2 s sound at night); 0.92 gives 2 (0.37/h), and both
     * become ordinary 30 s checks. On the 26 Dec shout test it catches the same 9/9 words, 1/3 screams and 10/20
     * playback clips (frozen-fold playback 4 vs 5 of 20). Chosen after seeing that diary, so the rest of the night of
     * 27 Dec is the first clean test of it.
     */
    val PHONE_STRICT = AudioPoint(0.92, 1, 4)
    val PHONE_MEDIUM = AudioPoint(0.82, 4, 4)

    // fusion_val_choices.csv (forest motion model), tiered at the 2/h and 5/h check budgets:
    //   (strict 0.5, medium 2.0, motion 0.95 2-of-3, W 10 s, check: none) and (... check: motion 0.95 single window).
    // Test (simulated pairing, with the simulated sound points): standard -> scream+struggle 68 %, scream only 64 %,
    //   false SOS 0.04/h; high -> 76 %, 64 %, silent struggle 25 %, falls 94 %, false SOS 0.04/h + 0.8 checks/h.
    // Since 2026-12-26 the sound points are the phone-calibrated ones (motion and the window are unchanged).
    val TIERED_STANDARD = TieredConfig(
        strict = PHONE_STRICT, medium = PHONE_MEDIUM,
        motionAnd = MotionPoint(0.95, 2, 3), windowS = 10.0, motionCheck = null,
    )
    val TIERED_HIGH = TIERED_STANDARD.copy(motionCheck = MotionPoint(0.95, 1, 1))
    val AUDIO_STANDARD = PHONE_MEDIUM
    val AUDIO_HIGH = AUDIO.getValue(5.0)
    val MOTION_STANDARD = MotionPoint(0.9, 2, 3)     // motion-alone choice at 2/h (comparison only)

    fun policy(mode: Mode, sensitivity: String): Policy = when (mode) {
        Mode.FUSED -> TieredFusion(if (sensitivity == "high") TIERED_HIGH else TIERED_STANDARD)
        Mode.AUDIO -> AudioOnly(if (sensitivity == "high") AUDIO_HIGH else AUDIO_STANDARD)
        Mode.MOTION -> MotionOnly(MOTION_STANDARD)
    }
}
