package com.shealert.app

/**
 * The alarm logic, one window at a time. Each piece mirrors the Python code the numbers were measured with:
 *  - [Smoother]    custom/stream_boost.py smooth(): mean p(Distress) of the last m windows; a non-voice window counts 0
 *                  and is never scored itself.
 *  - [KOfN]        custom/stream_sim.py alerts_from(): at least k of the last n windows pass the threshold.
 *  - [Refractory]  10 s of quiet after an alarm (stream_sim.alerts_from, motion_stream_experiment.alarm_times).
 *  - [TieredFusion] fusion/fusion_study.py, policy "tiered".
 */
class Smoother(private val m: Int) {
    private val recent = ArrayDeque<Double>()
    private var sum = 0.0

    /** p = null for a window the voice detector rejected. Returns the smoothed p, or null for a rejected window. */
    fun push(p: Double?): Double? {
        val v = p ?: 0.0
        recent.addLast(v); sum += v
        if (recent.size > m) sum -= recent.removeFirst()
        return if (p == null) null else sum / m
    }
}

class KOfN(private val k: Int, private val n: Int) {
    private val recent = ArrayDeque<Boolean>()
    private var count = 0

    fun push(hit: Boolean): Boolean {
        recent.addLast(hit); if (hit) count++
        if (recent.size > n && recent.removeFirst()) count--
        return count >= k
    }
}

class Refractory(private val seconds: Double = 10.0) {
    private var last = Double.NEGATIVE_INFINITY

    /** True when `active` at time t and the previous alarm was at least `seconds` ago. */
    fun fire(t: Double, active: Boolean): Boolean {
        if (!active || t - last < seconds) return false
        last = t
        return true
    }
}

/** An audio operating point (experiment 5): smoothed p(Distress) >= threshold in k of the last n windows. */
data class AudioPoint(val threshold: Double, val k: Int, val n: Int)

/** A motion operating point: 1 - P(Normal) >= threshold in k of the last m windows. */
data class MotionPoint(val threshold: Double, val k: Int, val m: Int)

enum class Decision { NONE, CHECK, SOS }

/** What the app does with the two channels. All three are offered so the demo can compare them live. */
interface Policy {
    val name: String
    fun onAudio(t: Double, pSmoothed: Double?): Decision
    fun onMotion(t: Double, pNotNormal: Double): Decision
}

/** Every audio alarm sends an SOS (the audio-alone baseline). */
class AudioOnly(point: AudioPoint, refractoryS: Double = 10.0) : Policy {
    override val name = "Audio only"
    private val thr = point.threshold
    private val rule = KOfN(point.k, point.n)
    private val ref = Refractory(refractoryS)
    override fun onAudio(t: Double, pSmoothed: Double?) =
        if (ref.fire(t, rule.push(pSmoothed != null && pSmoothed >= thr))) Decision.SOS else Decision.NONE
    override fun onMotion(t: Double, pNotNormal: Double) = Decision.NONE
}

/** Every motion alarm sends an SOS (the motion-alone baseline; not recommended, kept for the comparison). */
class MotionOnly(point: MotionPoint, refractoryS: Double = 10.0) : Policy {
    override val name = "Motion only"
    private val thr = point.threshold
    private val rule = KOfN(point.k, point.m)
    private val ref = Refractory(refractoryS)
    override fun onAudio(t: Double, pSmoothed: Double?) = Decision.NONE
    override fun onMotion(t: Double, pNotNormal: Double) =
        if (ref.fire(t, rule.push(pNotNormal >= thr))) Decision.SOS else Decision.NONE
}

/**
 * Tiered fusion (fusion_study.py "tiered"):
 *   SOS at once   when the strict audio point fires, or the medium audio point and the motion point are both active
 *                 within [windowS] seconds of each other;
 *   CHECK         ("Are you safe?" with a PIN countdown) when only the medium audio point or the motion-check point fires.
 * Separate refractories for SOS and for any alarm, exactly as the simulation counted them.
 */
data class TieredConfig(
    val strict: AudioPoint,
    val medium: AudioPoint,
    val motionAnd: MotionPoint,
    val windowS: Double,
    val motionCheck: MotionPoint?,
    val refractoryS: Double = 10.0,
)

class TieredFusion(private val c: TieredConfig) : Policy {
    override val name = "Fused (tiered)"
    private val strict = KOfN(c.strict.k, c.strict.n)
    private val medium = KOfN(c.medium.k, c.medium.n)
    private val motionAnd = KOfN(c.motionAnd.k, c.motionAnd.m)
    private val motionCheck = c.motionCheck?.let { KOfN(it.k, it.m) }
    private var lastAudioMedium = Double.NEGATIVE_INFINITY
    private var lastMotionAnd = Double.NEGATIVE_INFINITY
    private val sosRef = Refractory(c.refractoryS)
    private val anyRef = Refractory(c.refractoryS)

    override fun onAudio(t: Double, pSmoothed: Double?): Decision {
        val p = pSmoothed ?: Double.NEGATIVE_INFINITY
        val aStrict = strict.push(p >= c.strict.threshold)
        val aMed = medium.push(p >= c.medium.threshold)
        if (aMed) lastAudioMedium = t
        return decide(t, aStrict || (aMed && t - lastMotionAnd <= c.windowS), aMed)
    }

    override fun onMotion(t: Double, pNotNormal: Double): Decision {
        val mAnd = motionAnd.push(pNotNormal >= c.motionAnd.threshold)
        if (mAnd) lastMotionAnd = t
        val mCheck = c.motionCheck?.let { p -> motionCheck!!.push(pNotNormal >= p.threshold) } ?: false
        return decide(t, mAnd && t - lastAudioMedium <= c.windowS, mCheck)
    }

    private fun decide(t: Double, sos: Boolean, check: Boolean): Decision {
        val sosFired = sosRef.fire(t, sos)
        val anyFired = anyRef.fire(t, sos || check)
        return when {
            sosFired -> Decision.SOS
            anyFired -> Decision.CHECK
            else -> Decision.NONE
        }
    }
}

/** One clock for audio, motion and the demo simulator: seconds since boot. */
fun clockS(): Double = android.os.SystemClock.elapsedRealtimeNanos() / 1e9

/**
 * Scream check rule (27 Dec 2026, analysis/scream_check.py): YAMNet "Screaming" >= threshold in k of the last n
 * windows; a window the voice check rejected counts 0. After it fires it stays quiet for [refractoryS] seconds, so one
 * scream asks once. Offline (clean recordings): 62 % of unseen screams [53, 72], 0 % of talk and angry shouting,
 * about 1 % of laughs and children playing, 9 % of crying; muffled (pocket-like) screams only 6 %.
 */
class ScreamRule(private val point: AudioPoint, refractoryS: Double = 30.0) {
    private val kofn = KOfN(point.k, point.n)
    private val ref = Refractory(refractoryS)

    /** pScream = null for a window the voice check rejected. True on the window where the rule fires. */
    fun push(t: Double, pScream: Double?): Boolean = ref.fire(t, kofn.push((pScream ?: 0.0) >= point.threshold))
}
