package com.shealert.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.SystemClock
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.GraphicEq
import androidx.compose.material.icons.filled.Shield
import androidx.compose.material.icons.filled.Vibration
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import kotlinx.coroutines.delay

private val Purple = Color(0xFF6A1B9A)
private val Danger = Color(0xFFC62828)
private val Amber = Color(0xFFEF6C00)
private val Ok = Color(0xFF2E7D32)

class MainActivity : ComponentActivity() {
    private lateinit var settings: Settings
    private val askPermissions = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { r ->
        if (r[Manifest.permission.RECORD_AUDIO] == true) startProtection()
        else AppState.log("Microphone permission refused: protection not started")
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        settings = Settings(this)
        setContent {
            MaterialTheme(colorScheme = lightColorScheme(primary = Purple, error = Danger)) {
                Surface(Modifier.fillMaxSize(), color = Color(0xFFF7F3FA)) { Screen() }
            }
        }
    }

    private fun start() {
        val need = mutableListOf(Manifest.permission.RECORD_AUDIO, Manifest.permission.POST_NOTIFICATIONS,
            Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION)
        if (!settings.testMode) need += Manifest.permission.SEND_SMS
        val missing = need.filter { checkSelfPermission(it) != PackageManager.PERMISSION_GRANTED }
        if (missing.isEmpty()) startProtection() else askPermissions.launch(missing.toTypedArray())
    }

    private fun panic() {
        if (AppState.live.value.running) startService(Intent(this, MonitorService::class.java).setAction(MonitorService.ACTION_PANIC))
        else SosSender(this, settings).send("panic button")
    }

    @Composable
    private fun Screen() {
        val s by AppState.live.collectAsStateWithLifecycle()
        var mode by remember { mutableStateOf(settings.mode) }
        var sens by remember { mutableStateOf(settings.sensitivity) }
        Box(Modifier.fillMaxSize()) {
            Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Header(s.running)
                Button(
                    onClick = { if (s.running) stopProtection() else start() },
                    modifier = Modifier.fillMaxWidth().height(56.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = if (s.running) Color.DarkGray else Purple),
                ) { Text(if (s.running) "Stop protection" else "Start protection", fontSize = 18.sp) }

                Section("Detection mode") {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf(Mode.FUSED to "Fused ★", Mode.AUDIO to "Audio only", Mode.MOTION to "Motion only").forEach { (m, label) ->
                            FilterChip(selected = mode == m, enabled = !s.running, onClick = { mode = m; settings.mode = m }, label = { Text(label) })
                        }
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf("standard" to "Standard", "high" to "High sensitivity").forEach { (v, label) ->
                            FilterChip(selected = sens == v, enabled = !s.running && mode != Mode.MOTION, onClick = { sens = v; settings.sensitivity = v }, label = { Text(label) })
                        }
                    }
                    Text(modeHelp(mode), fontSize = 13.sp, color = Color.Gray)
                }

                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    Meter(Modifier.weight(1f), Icons.Default.GraphicEq, "Audio", s.pDistress,
                        if (!s.running || mode == Mode.MOTION) "off" else if (s.voice) "voice" else "no voice",
                        s.judgeMs?.let { "%.0f ms per check · %d checks".format(it, s.judgeCalls) } ?: "model runs only on voice",
                        if (s.windowsDropped > 0) "${s.windowsDropped} windows dropped" else null)
                    Meter(Modifier.weight(1f), Icons.Default.Vibration, "Motion", s.pThreatMotion,
                        if (!s.running || mode == Mode.AUDIO) "off" else "sensors on",
                        s.motionRateHz?.let { "sensor %.0f Hz → 50 Hz".format(it) } ?: "1 window per second", null)
                }

                Button(onClick = { panic() }, modifier = Modifier.fillMaxWidth().height(64.dp), shape = RoundedCornerShape(16.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = Danger)) {
                    Text("SOS NOW", fontSize = 22.sp, fontWeight = FontWeight.Bold)
                }
                s.lastSos?.let { Text("Last SOS: $it", color = Danger, fontSize = 13.sp) }

                Section("Event log") {
                    if (s.log.isEmpty()) Text("Nothing yet.", color = Color.Gray, fontSize = 13.sp)
                    s.log.take(25).forEach { e ->
                        Row {
                            Text(e.time, fontSize = 12.sp, color = Color.Gray, modifier = Modifier.width(64.dp))
                            Text(e.text, fontSize = 12.sp, color = when (e.level) { Decision.SOS -> Danger; Decision.CHECK -> Amber; else -> Color.Black })
                        }
                    }
                }
                SettingsSection(s.running)
                Text("Prototype. Accuracy figures come from simulated streams, not from phone tests. All audio and motion are processed on the phone.",
                    fontSize = 11.sp, color = Color.Gray)
            }
            if (s.pendingCheckUntil != null) CheckOverlay(s.pendingCheckUntil!!, s.checkReason ?: "")
        }
    }

    private fun modeHelp(m: Mode) = when (m) {
        Mode.FUSED -> "Strong scream, or sound + struggle together → SOS at once. One sign alone → \"Are you safe?\" with a PIN countdown."
        Mode.AUDIO -> "Every audio alarm sends an SOS (comparison baseline)."
        Mode.MOTION -> "Every motion alarm sends an SOS (comparison baseline; many false alarms when walking or running)."
    }

    @Composable
    private fun Header(running: Boolean) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(44.dp).background(Purple, CircleShape), contentAlignment = Alignment.Center) {
                Icon(Icons.Default.Shield, null, tint = Color.White)
            }
            Spacer(Modifier.width(12.dp))
            Column(Modifier.weight(1f)) {
                Text("SheAlert", fontSize = 24.sp, fontWeight = FontWeight.Bold, color = Purple)
                Text(if (running) "Protection is ON" else "Protection is off", color = if (running) Ok else Color.Gray)
            }
            if (settings.testMode) Text("TEST MODE", color = Amber, fontWeight = FontWeight.Bold, fontSize = 12.sp,
                modifier = Modifier.background(Color(0xFFFFF3E0), RoundedCornerShape(8.dp)).padding(horizontal = 8.dp, vertical = 4.dp))
        }
    }

    @Composable
    private fun Section(title: String, content: @Composable () -> Unit) {
        Card(Modifier.fillMaxWidth(), colors = CardDefaults.cardColors(containerColor = Color.White)) {
            Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(title, fontWeight = FontWeight.SemiBold, fontSize = 16.sp)
                content()
            }
        }
    }

    @Composable
    private fun Meter(mod: Modifier, icon: androidx.compose.ui.graphics.vector.ImageVector, title: String, p: Double?, status: String, sub: String, warn: String?) {
        Card(mod, colors = CardDefaults.cardColors(containerColor = Color.White)) {
            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(icon, null, tint = Purple); Spacer(Modifier.width(6.dp))
                    Text(title, fontWeight = FontWeight.SemiBold); Spacer(Modifier.weight(1f))
                    Text(status, fontSize = 11.sp, color = Color.Gray)
                }
                val v = (p ?: 0.0).toFloat().coerceIn(0f, 1f)
                Text(p?.let { "%.2f".format(it) } ?: "–", fontSize = 26.sp, fontWeight = FontWeight.Bold,
                    color = if (v >= 0.7f) Danger else if (v >= 0.5f) Amber else Color.Black)
                LinearProgressIndicator(progress = { v }, modifier = Modifier.fillMaxWidth(),
                    color = if (v >= 0.7f) Danger else if (v >= 0.5f) Amber else Purple)
                Text(sub, fontSize = 11.sp, color = Color.Gray)
                warn?.let { Text(it, fontSize = 11.sp, color = Amber) }
            }
        }
    }

    @Composable
    private fun SettingsSection(running: Boolean) {
        var contacts by remember { mutableStateOf(settings.contacts) }
        var pin by remember { mutableStateOf(settings.pin) }
        var test by remember { mutableStateOf(settings.testMode) }
        Section("Settings") {
            OutlinedTextField(contacts, { contacts = it; settings.contacts = it }, label = { Text("Emergency contacts (phone numbers, comma separated)") },
                modifier = Modifier.fillMaxWidth(), keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Phone))
            OutlinedTextField(pin, { if (it.length <= 6 && it.all(Char::isDigit)) { pin = it; settings.pin = it } }, label = { Text("Safety PIN") },
                modifier = Modifier.fillMaxWidth(), visualTransformation = PasswordVisualTransformation(),
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.NumberPassword))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("Test mode")
                    Text(if (test) "SOS is shown here, no SMS is sent" else "SOS sends a real SMS to your contacts", fontSize = 12.sp, color = Color.Gray)
                }
                Switch(test, { test = it; settings.testMode = it }, enabled = !running)
            }
        }
    }

    @Composable
    private fun CheckOverlay(until: Long, reason: String) {
        var now by remember { mutableLongStateOf(SystemClock.elapsedRealtime()) }
        var entered by remember { mutableStateOf("") }
        var wrong by remember { mutableStateOf(false) }
        LaunchedEffect(until) { while (true) { now = SystemClock.elapsedRealtime(); delay(200) } }
        val left = ((until - now) / 1000).coerceAtLeast(0)
        Box(Modifier.fillMaxSize().background(Color(0xEE7F0000)), contentAlignment = Alignment.Center) {
            Column(Modifier.padding(28.dp), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(14.dp)) {
                Text("Are you safe?", color = Color.White, fontSize = 34.sp, fontWeight = FontWeight.Bold)
                Text("$left", color = Color.White, fontSize = 72.sp, fontWeight = FontWeight.Bold)
                Text("An SOS is sent when the countdown ends.", color = Color.White)
                Text(reason, color = Color(0xFFFFCDD2), fontSize = 12.sp)
                OutlinedTextField(entered, { if (it.length <= 6) entered = it; wrong = false }, label = { Text("PIN", color = Color.White) },
                    visualTransformation = PasswordVisualTransformation(), singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.NumberPassword))
                if (wrong) Text("Wrong PIN", color = Color.Yellow)
                Button(onClick = { if (entered == settings.pin) MonitorService.cancelCheck() else wrong = true },
                    colors = ButtonDefaults.buttonColors(containerColor = Ok), modifier = Modifier.fillMaxWidth()) { Text("I'm safe") }
                OutlinedButton(onClick = { panic() }, modifier = Modifier.fillMaxWidth()) { Text("Send SOS now", color = Color.White) }
            }
        }
    }
}
