package com.shealert.app

import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * motion_rf_v2 on the phone: the 68 rotation-invariant features of shealert_motion_pipeline/src/baseline.py
 * (window_features kind='invariant') + the three seed forests exported by src/export_rf_android.py.
 * Output [Struggle, Forced, Normal, Fall]; the motion score is 1 - P(Normal).
 * Chosen over the LSTM because the fusion study measured far fewer everyday false alarms with it
 * (shealert_audio_pipeline/output/fusion_study vs fusion_study_lstm). Re-checked 2026-12-15 with augmented training
 * (fusion_study_lstm_aug: 1.69 false SOS/h vs 0.04; fusion_study_rf_aug: more checks, no clear gain), so the forest stays.
 */
class MotionForest(stream: InputStream) {
    private class Tree(val feature: ByteArray, val threshold: DoubleArray, val next: IntArray, val leaf: FloatArray)

    private val forests: List<List<Tree>>
    val nClasses: Int

    init {
        val b = ByteBuffer.wrap(stream.use { it.readBytes() }).order(ByteOrder.LITTLE_ENDIAN)
        val magic = ByteArray(4).also { b.get(it) }
        require(String(magic) == "SARF") { "not a SheAlert forest file" }
        require(b.int == 1)
        nClasses = b.int
        require(b.int == N_FEATURES)
        forests = List(b.int) {
            List(b.int) {
                val n = b.int
                val f = ByteArray(n); val t = DoubleArray(n); val nx = IntArray(n)
                val leaves = ArrayList<Float>()
                for (i in 0 until n) {
                    f[i] = b.get()
                    if (f[i] < 0) { nx[i] = leaves.size; repeat(nClasses) { leaves.add(b.float) } }
                    else { t[i] = b.double; nx[i] = b.int }
                }
                Tree(f, t, nx, leaves.toFloatArray())
            }
        }
    }

    fun predictFeatures(x: FloatArray): DoubleArray {
        val out = DoubleArray(nClasses)
        for (trees in forests) {
            val acc = DoubleArray(nClasses)
            for (tr in trees) {
                var n = 0
                while (tr.feature[n] >= 0) n = if (x[tr.feature[n].toInt()].toDouble() <= tr.threshold[n]) n + 1 else tr.next[n]
                val o = tr.next[n]
                for (c in 0 until nClasses) acc[c] += tr.leaf[o + c]
            }
            for (c in 0 until nClasses) out[c] += acc[c] / trees.size
        }
        for (c in 0 until nClasses) out[c] /= forests.size
        return out
    }

    /** window: 100 rows x [ax, ay, az, gx, gy, gz]. */
    fun classify(window: Array<FloatArray>): FloatArray = predictFeatures(features(window)).let { p -> FloatArray(p.size) { p[it].toFloat() } }

    companion object {
        const val N_FEATURES = 68
        private const val HZ = 50.0
        private val BANDS = listOf(0.3 to 2.0, 2.0 to 5.0, 5.0 to 10.0, 10.0 to 25.0)

        /** baseline.invariant_channels: along/across gravity, so the phone's orientation in the pocket does not matter. */
        fun invariantChannels(w: Array<FloatArray>): Array<FloatArray> {
            val n = w.size
            var gx = 0.0; var gy = 0.0; var gz = 0.0
            for (r in w) { gx += r[0]; gy += r[1]; gz += r[2] }
            gx /= n; gy /= n; gz /= n
            val gn = sqrt(gx * gx + gy * gy + gz * gz) + 1e-9
            val ux = gx / gn; val uy = gy / gn; val uz = gz / gn
            val c = Array(6) { FloatArray(n) }
            for (i in 0 until n) {
                val ax = w[i][0].toDouble(); val ay = w[i][1].toDouble(); val az = w[i][2].toDouble()
                val px = w[i][3].toDouble(); val py = w[i][4].toDouble(); val pz = w[i][5].toDouble()
                val along = ax * ux + ay * uy + az * uz
                val hx = ax - along * ux; val hy = ay - along * uy; val hz = az - along * uz
                val galong = px * ux + py * uy + pz * uz
                val qx = px - galong * ux; val qy = py - galong * uy; val qz = pz - galong * uz
                c[0][i] = (along - gn).toFloat()
                c[1][i] = sqrt(hx * hx + hy * hy + hz * hz).toFloat()
                c[2][i] = galong.toFloat()
                c[3][i] = sqrt(qx * qx + qy * qy + qz * qz).toFloat()
                c[4][i] = sqrt(ax * ax + ay * ay + az * az).toFloat()
                c[5][i] = sqrt(px * px + py * py + pz * pz).toFloat()
            }
            return c
        }

        /** baseline._invariant_features: 6 channels x 10 statistics + 2 magnitudes x 4 spectral bands = 68 values. */
        fun features(w: Array<FloatArray>): FloatArray {
            val ch = invariantChannels(w)
            val f = ArrayList<Double>(N_FEATURES)
            for (v in ch) {
                val n = v.size
                val meanF = v.sumOf { it.toDouble() }.div(n).toFloat()
                val mean = meanF.toDouble()
                var m2 = 0.0; var m3 = 0.0; var m4 = 0.0; var sq = 0.0; var ad = 0.0
                var mn = Double.POSITIVE_INFINITY; var mx = Double.NEGATIVE_INFINITY
                for (i in 0 until n) {
                    val x = v[i].toDouble(); val d = x - mean
                    m2 += d * d; m3 += d * d * d; m4 += d * d * d * d; sq += x * x
                    if (x < mn) mn = x; if (x > mx) mx = x
                    if (i > 0) ad += kotlin.math.abs(x - v[i - 1])
                }
                m2 /= n; m3 /= n; m4 /= n
                var zc = 0
                for (i in 1 until n) if (sign(v[i] - meanF) != sign(v[i - 1] - meanF)) zc++
                // scipy: (near-)constant data -> skew/kurtosis NaN -> nan_to_num -> 0
                val flat = m2 <= (1e-6 * mean) * (1e-6 * mean)
                f += listOf(mean, sqrt(m2), mn, mx, mx - mn, sqrt(sq / n), ad / (n - 1), zc.toDouble(),
                    if (flat) 0.0 else m3 / Math.pow(m2, 1.5), if (flat) 0.0 else m4 / (m2 * m2) - 3.0)
            }
            for (c in intArrayOf(4, 5)) {
                val v = ch[c]; val n = v.size
                val meanF = v.sumOf { it.toDouble() }.div(n).toFloat()
                val d = DoubleArray(n) { (v[it] - meanF).toDouble() }
                val power = DoubleArray(n / 2 + 1) { k ->
                    var re = 0.0; var im = 0.0
                    for (t in 0 until n) { val a = 2 * PI * k * t / n; re += d[t] * cos(a); im -= d[t] * sin(a) }
                    re * re + im * im
                }
                val tot = power.sum() + 1e-9
                for ((lo, hi) in BANDS) {
                    var s = 0.0
                    for (k in power.indices) { val fr = k * HZ / n; if (fr >= lo && fr < hi) s += power[k] }
                    f += s / tot
                }
            }
            return FloatArray(N_FEATURES) { val x = f[it]; if (x.isNaN()) 0f else x.toFloat() }
        }

        private fun sign(x: Float) = if (x > 0f) 1 else if (x < 0f) -1 else 0
    }
}
