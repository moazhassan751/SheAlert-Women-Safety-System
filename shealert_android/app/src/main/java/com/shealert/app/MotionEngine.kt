package com.shealert.app

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock

/**
 * Accelerometer (with gravity) + gyroscope -> one 50 Hz grid (linear interpolation) -> 100-sample windows every
 * 50 samples -> motion_rf_v2 forest (68 invariant features) -> 1 - P(Normal). Follows shealert_motion_pipeline/docs/app_integration.md.
 */
class MotionEngine(context: Context, private val model: MotionForest, private val onWindow: (t: Double, pNotNormal: Double, probs: FloatArray) -> Unit) :
    SensorEventListener {
    private val sm = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val worker = HandlerThread("shealert-motion").apply { start() }
    private val handler = Handler(worker.looper)
    private val grid = Window50Hz { w -> classify(w) }
    private val t0 = SystemClock.elapsedRealtimeNanos()
    private var events = 0
    private var rateT = SystemClock.elapsedRealtime()

    fun start() {
        sm.registerListener(this, sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER), 10_000, handler)
        sm.registerListener(this, sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE), 10_000, handler)
    }

    fun stop() {
        sm.unregisterListener(this)
        worker.quitSafely()
    }

    private fun classify(w: Array<FloatArray>) {
        val p = model.classify(w)
        val t = (SystemClock.elapsedRealtimeNanos() - t0) / 1e9
        onWindow(t, 1.0 - p[2], p)
    }

    override fun onSensorChanged(e: SensorEvent) {
        grid.onEvent(e.timestamp, e.sensor.type, e.values)
        if (e.sensor.type == Sensor.TYPE_ACCELEROMETER && ++events % 200 == 0) {
            val now = SystemClock.elapsedRealtime()
            val hz = 200_000.0 / (now - rateT).coerceAtLeast(1)
            rateT = now
            AppState.live.value = AppState.live.value.copy(motionRateHz = hz)
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
}

/** The motion team's resampler (docs/app_integration.md section 3), unchanged apart from taking raw values. */
class Window50Hz(private val onWindow: (Array<FloatArray>) -> Unit) {
    private class Sample(val tNs: Long, val x: Float, val y: Float, val z: Float)

    private val dtNs = 20_000_000L
    private val acc = ArrayDeque<Sample>()
    private val gyr = ArrayDeque<Sample>()
    private val rows = ArrayDeque<FloatArray>()
    private var nextT = -1L
    private var sinceEmit = 0

    fun onEvent(tNs: Long, type: Int, v: FloatArray) {
        val s = Sample(tNs, v[0], v[1], v[2])
        when (type) {
            Sensor.TYPE_ACCELEROMETER -> acc.addLast(s)
            Sensor.TYPE_GYROSCOPE -> gyr.addLast(s)
            else -> return
        }
        if (nextT < 0 && acc.isNotEmpty() && gyr.isNotEmpty()) nextT = maxOf(acc.first().tNs, gyr.first().tNs)
        while (nextT >= 0 && (acc.lastOrNull()?.tNs ?: -1) >= nextT && (gyr.lastOrNull()?.tNs ?: -1) >= nextT) {
            val a = interp(acc, nextT) ?: break
            val g = interp(gyr, nextT) ?: break
            rows.addLast(floatArrayOf(a[0], a[1], a[2], g[0], g[1], g[2]))
            if (rows.size > 100) rows.removeFirst()
            nextT += dtNs
            if (rows.size == 100 && ++sinceEmit >= 50) { sinceEmit = 0; onWindow(rows.toTypedArray()) }
        }
    }

    private fun interp(q: ArrayDeque<Sample>, t: Long): FloatArray? {
        while (q.size >= 2 && q[1].tNs <= t) q.removeFirst()
        if (q.size < 2) return null
        val a = q[0]; val b = q[1]
        if (t < a.tNs) return null
        val f = (t - a.tNs).toFloat() / (b.tNs - a.tNs)
        return floatArrayOf(a.x + f * (b.x - a.x), a.y + f * (b.y - a.y), a.z + f * (b.z - a.z))
    }
}
