package com.shealert.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * Kotlin port vs Python (src/export_rf_android.py fixture: synthetic windows, their scikit-learn features and
 * motion_rf_v2 probabilities). Window 0 is a perfectly still phone (zero variance), only checked for not crashing:
 * float32 rounding in numpy decides its tiny statistics.
 */
class MotionForestTest {
    private val fixture = org.json.JSONObject(File("src/test/resources/motion_rf_fixture.json").readText())
    private fun windows() = fixture.getJSONArray("windows").let { a ->
        List(a.length()) { i -> a.getJSONArray(i).let { w -> Array(w.length()) { r -> w.getJSONArray(r).let { row -> FloatArray(6) { row.getDouble(it).toFloat() } } } } }
    }
    private fun matrix(key: String) = fixture.getJSONArray(key).let { a -> List(a.length()) { i -> a.getJSONArray(i).let { r -> DoubleArray(r.length()) { r.getDouble(it) } } } }

    @Test
    fun featuresMatchPython() {
        val ws = windows(); val want = matrix("features")
        var worst = 0.0
        for (i in 1 until ws.size) {
            val got = MotionForest.features(ws[i])
            for (j in got.indices) {
                val err = kotlin.math.abs(got[j] - want[i][j]) / (1.0 + kotlin.math.abs(want[i][j]))
                if (err > worst) worst = err
                assertTrue("window $i feature $j: ${got[j]} vs ${want[i][j]}", err < 1e-4)
            }
        }
        println("worst relative feature difference: $worst")
    }

    @Test
    fun probabilitiesMatchScikitLearn() {
        val forest = MotionForest(File("src/main/assets/motion_rf_v2.bin").inputStream())
        val ws = windows(); val want = matrix("proba")
        var worst = 0.0
        for (i in 1 until ws.size) {
            val p = forest.classify(ws[i])
            for (c in 0 until 4) worst = maxOf(worst, kotlin.math.abs(p[c] - want[i][c]))
        }
        println("worst probability difference: $worst")
        assertTrue("worst probability difference $worst", worst < 0.01)
        val still = forest.classify(ws[0])
        assertEquals(1.0, still.sum().toDouble(), 1e-4)
    }
}
