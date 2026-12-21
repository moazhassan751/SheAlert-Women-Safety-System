package com.shealert.app

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager

/**
 * Is the phone put away (pocket or bag)? Uses the proximity sensor, the one that turns the screen off during calls:
 * covered = near. Prefers the wake-up sensor, which keeps reporting with the screen off (on the Infinix X6878 the
 * phone's own pocket mode uses it the same way). [near] is null when the phone has no proximity sensor or it has not
 * reported yet; then [MotionGate] falls back to the screen alone, so motion detection is never switched off by mistake.
 */
class PocketSensor(context: Context) : SensorEventListener {
    private val sm = context.getSystemService(SensorManager::class.java)
    private val sensor: Sensor? = sm?.getDefaultSensor(Sensor.TYPE_PROXIMITY, true) ?: sm?.getDefaultSensor(Sensor.TYPE_PROXIMITY)
    @Volatile var near: Boolean? = null
        private set

    fun start() { sensor?.let { sm?.registerListener(this, it, SensorManager.SENSOR_DELAY_NORMAL) } }
    fun stop() { runCatching { sm?.unregisterListener(this) } }

    override fun onSensorChanged(e: SensorEvent) {
        near = e.values[0] < (sensor?.maximumRange ?: 5f)   // far = the maximum range, by the Android convention
    }

    override fun onAccuracyChanged(s: Sensor?, accuracy: Int) {}
}
