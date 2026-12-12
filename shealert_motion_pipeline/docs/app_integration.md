# Using the motion model in the Android app (Modules 1 and 9)

Model: `models/motion_lstm_v1/motion_lstm.tflite` (323 kB, built-in TFLite ops only).
Details and numbers: `models/motion_lstm_v1/model_card.json`.

## 1. What the model wants (the contract)

| Item | Value |
|---|---|
| Input | one window, shape `[1, 100, 6]`, float32 |
| Channels, in this order | `ax, ay, az` (m/s², **with gravity**), `gx, gy, gz` (rad/s) |
| Rate | 50 Hz, evenly spaced (100 samples = 2 s) |
| New window every | 50 samples (1 s, 50 % overlap) |
| Output | `[1, 4]` probabilities: `[Struggle, Forced, Normal, Fall]` |
| Inside the model | rotation-invariant channels and standardisation. Do **not** do these in the app. |

Use `Sensor.TYPE_ACCELEROMETER` (not `TYPE_LINEAR_ACCELERATION`, which removes gravity) and `Sensor.TYPE_GYROSCOPE`.

## 2. The three jobs the app has to do

1. **Collect** accelerometer and gyroscope events in a foreground service (Android stops background sensor
   listeners on many phones; use a foreground service with a notification, plus a partial wake lock if needed).
2. **Resample** both sensors onto one 50 Hz grid. The two sensors deliver events at different times and often at
   different rates (training data had phones at 50, 100, ~400 and ~500 Hz). Linear interpolation, as in
   `src/preprocess.py`.
3. **Window and call the model**: keep the last 100 rows and run the model every 50 new rows.

Low-pass: training used a 20 Hz low-pass before resampling. At 50 Hz output this matters little. If the phone
delivers well above 100 Hz, average the raw events falling inside each 20 ms bin before interpolating (a cheap
low-pass) instead of picking single samples.

## 3. Kotlin sketch

```kotlin
// build.gradle (app):  implementation("org.tensorflow:tensorflow-lite:2.16.1")
// Put motion_lstm.tflite in app/src/main/assets/ and add to android { aaptOptions { noCompress += "tflite" } }

class MotionClassifier(context: Context) {
    private val interpreter: Interpreter
    init {
        val fd = context.assets.openFd("motion_lstm.tflite")
        val buf = FileInputStream(fd.fileDescriptor).channel
            .map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        interpreter = Interpreter(buf)
    }
    /** window: 100 rows x 6 values [ax,ay,az,gx,gy,gz]. Returns [Struggle, Forced, Normal, Fall]. */
    fun classify(window: Array<FloatArray>): FloatArray {
        val input = arrayOf(window)               // [1][100][6]
        val output = Array(1) { FloatArray(4) }   // [1][4]
        interpreter.run(input, output)
        return output[0]
    }
}

private class Sample(val tNs: Long, val x: Float, val y: Float, val z: Float)

/** Feeds raw sensor events in, calls onWindow() with 100x6 windows every 50 grid samples. */
class Window50Hz(private val onWindow: (Array<FloatArray>) -> Unit) {
    private val dtNs = 20_000_000L                 // 50 Hz
    private val acc = ArrayDeque<Sample>()
    private val gyr = ArrayDeque<Sample>()
    private val rows = ArrayDeque<FloatArray>()    // grid rows, newest last
    private var nextT = -1L
    private var sinceEmit = 0

    fun onEvent(e: SensorEvent) {
        val s = Sample(e.timestamp, e.values[0], e.values[1], e.values[2])  // same clock for both sensors
        when (e.sensor.type) {
            Sensor.TYPE_ACCELEROMETER -> acc.addLast(s)
            Sensor.TYPE_GYROSCOPE -> gyr.addLast(s)
            else -> return
        }
        if (nextT < 0 && acc.isNotEmpty() && gyr.isNotEmpty()) nextT = maxOf(acc.first().tNs, gyr.first().tNs)
        while (nextT >= 0 && acc.lastOrNull()?.let { it.tNs >= nextT } == true &&
               gyr.lastOrNull()?.let { it.tNs >= nextT } == true) {
            val a = interp(acc, nextT) ?: break
            val g = interp(gyr, nextT) ?: break
            rows.addLast(floatArrayOf(a[0], a[1], a[2], g[0], g[1], g[2]))
            if (rows.size > 100) rows.removeFirst()
            nextT += dtNs
            if (rows.size == 100 && ++sinceEmit >= 50) { sinceEmit = 0; onWindow(rows.toTypedArray()) }
        }
    }

    /** Linear interpolation at time t; drops samples that are no longer needed. */
    private fun interp(q: ArrayDeque<Sample>, t: Long): FloatArray? {
        while (q.size >= 2 && q[1].tNs <= t) q.removeFirst()
        if (q.size < 2) return null
        val a = q[0]; val b = q[1]
        if (t < a.tNs) return null
        val f = (t - a.tNs).toFloat() / (b.tNs - a.tNs)
        return floatArrayOf(a.x + f * (b.x - a.x), a.y + f * (b.y - a.y), a.z + f * (b.z - a.z))
    }
}

// Registering (inside the foreground service):
//   sm.registerListener(listener, sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER), 10_000)  // ask for 100 Hz
//   sm.registerListener(listener, sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE),      10_000)
// 10_000 microseconds = 100 Hz. Android treats this as a hint; the resampler handles whatever arrives.
```

## 4. Turning probabilities into an alert (not validated: your decision)

The model only gives one probability vector per second. What counts as an alert is **not** something we tested.
Reasonable starting point, to be tuned on real phones:
- Threat score = `P(Struggle) + P(Forced)`; fall score = `P(Fall)`.
- Require several windows in a row (for example 3 of the last 5) before raising anything, because single windows
  are noisy and walking triggers false threats in 17-30 % of windows (see limitations).
- Treat the motion result as one input to the app's own decision (audio, user confirmation), not as an alarm by itself.

## 5. Limitations to keep in mind

- Cross-validated recall: Struggle 0.52, Forced 0.64, Normal 0.74, Fall 0.90 (people the model had never seen).
- Everyday activities in trousers: 8.5 % of windows flagged as a threat, 23 % for walking, 15 % for sitting down
  labelled as a fall.
- Threat data was recorded in a **trouser** pocket; our own Normal data in a **kameez** pocket. The model is meant
  for a phone in a trouser pocket. Other placements (hand, bag, kameez) are not covered.
- Trained on 6 threat subjects, so expect lower accuracy on new people and phones.

## 6. Check the app against Python before trusting it

Log a few windows from the phone (CSV: 100 rows x 6), run them through `motion_lstm.tflite` in Python
(`tf.lite.Interpreter`) and compare with the app's output. They should agree to about 1e-4. If not, the usual
causes are: linear acceleration instead of accelerometer, wrong channel order, units in g instead of m/s²,
or the rate not being 50 Hz.
