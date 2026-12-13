package com.shealert.app

import android.Manifest
import android.annotation.SuppressLint
import android.content.Intent
import android.content.pm.PackageManager
import android.location.Location
import android.location.LocationManager
import android.net.Uri
import android.os.Bundle
import android.os.PowerManager
import android.os.SystemClock
import android.provider.ContactsContract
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
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Contacts
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.GraphicEq
import androidx.compose.material.icons.filled.History
import androidx.compose.material.icons.filled.Home
import androidx.compose.material.icons.filled.Place
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Shield
import androidx.compose.material.icons.filled.Vibration
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import kotlinx.coroutines.delay
import java.util.Locale
import android.provider.Settings as AndroidSettings

private val Purple = Color(0xFF6A1B9A)
private val Danger = Color(0xFFC62828)
private val Amber = Color(0xFFEF6C00)
private val Ok = Color(0xFF2E7D32)
private val Bg = Color(0xFFF7F3FA)

private enum class Tab(val label: String, val icon: ImageVector) {
    HOME("Home", Icons.Default.Home), CONTACTS("Contacts", Icons.Default.Contacts), ZONES("Safe zones", Icons.Default.Place),
    HISTORY("History", Icons.Default.History), SETTINGS("Settings", Icons.Default.Settings)
}

class MainActivity : ComponentActivity() {
    private lateinit var settings: Settings
    private var onboarded = mutableStateOf(false)
    private var permTick = mutableIntStateOf(0)   // bumps after a permission answer so the screens re-read the state

    private val askStart = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { r ->
        permTick.intValue++
        if (r[Manifest.permission.RECORD_AUDIO] == true || has(Manifest.permission.RECORD_AUDIO)) startProtection()
        else AppState.log("Microphone permission refused: protection not started")
    }
    private val askAll = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { permTick.intValue++ }
    private val pickContact = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { r ->
        val uri = r.data?.data ?: return@registerForActivityResult
        runCatching {
            contentResolver.query(uri, arrayOf(ContactsContract.CommonDataKinds.Phone.DISPLAY_NAME, ContactsContract.CommonDataKinds.Phone.NUMBER), null, null, null)?.use { c ->
                if (c.moveToFirst()) addContact(c.getString(0) ?: "Contact", c.getString(1) ?: "")
            }
        }.onFailure { AppState.log("Could not read the contact: ${it.message}") }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        Store.load(this)
        settings = Settings(this)
        onboarded.value = settings.onboarded
        setContent {
            MaterialTheme(colorScheme = lightColorScheme(primary = Purple, error = Danger)) {
                Surface(Modifier.fillMaxSize().background(Bg).safeDrawingPadding(), color = Bg) { if (onboarded.value) App() else Onboarding() }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        permTick.intValue++   // the user may come back from the system settings (battery, permissions)
    }

    // ------------------------------------------------------------------ actions
    private fun has(p: String) = checkSelfPermission(p) == PackageManager.PERMISSION_GRANTED

    private fun neededPermissions(): List<String> = listOf(Manifest.permission.RECORD_AUDIO, Manifest.permission.POST_NOTIFICATIONS,
        Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION, Manifest.permission.SEND_SMS)

    private fun start() {
        val need = neededPermissions().filter { !has(it) && (it != Manifest.permission.SEND_SMS || !settings.testMode) }
        if (need.isEmpty()) startProtection() else askStart.launch(need.toTypedArray())
    }

    private fun panic() = SosController.trigger(this, "panic button pressed", panic = true)

    private fun batteryExempt() = getSystemService(PowerManager::class.java).isIgnoringBatteryOptimizations(packageName)

    @SuppressLint("BatteryLife")
    private fun askBattery() = runCatching {
        startActivity(Intent(AndroidSettings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:$packageName")))
    }

    private fun addContact(name: String, number: String) {
        val n = number.filter { it.isDigit() || it == '+' }
        if (n.length < 5) { AppState.log("Not a phone number: \"$number\""); return }
        if (Store.contacts.value.any { it.number == n }) return
        Store.setContacts(Store.contacts.value + Contact(name.ifBlank { n }, n))
    }

    @SuppressLint("MissingPermission")
    private fun currentLocation(done: (Location?) -> Unit) {
        if (!has(Manifest.permission.ACCESS_FINE_LOCATION) && !has(Manifest.permission.ACCESS_COARSE_LOCATION)) return done(null)
        val lm = getSystemService(LocationManager::class.java)
        val provider = listOf(LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER).firstOrNull { lm.isProviderEnabled(it) }
        val last = listOf(LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER, LocationManager.FUSED_PROVIDER)
            .mapNotNull { runCatching { lm.getLastKnownLocation(it) }.getOrNull() }.maxByOrNull { it.time }
        if (provider == null) return done(last)
        runCatching { lm.getCurrentLocation(provider, null, mainExecutor) { done(it ?: last) } }.onFailure { done(last) }
    }

    // ------------------------------------------------------------------ onboarding
    @Composable
    private fun Onboarding() {
        var name by remember { mutableStateOf(settings.userName) }
        var pin by remember { mutableStateOf(settings.pin) }
        val tick = permTick.intValue
        Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(20.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
            Header(false)
            Text("Welcome", fontSize = 26.sp, fontWeight = FontWeight.Bold)
            Text("SheAlert listens for distress sounds (screams, shouting for help) and watches the phone's motion for struggles and falls. " +
                "Everything is processed on this phone: no audio is recorded or uploaded. If it hears or feels danger, it first asks \"Are you safe?\". " +
                "If you do not answer with your PIN, it sends an SOS with your location to your emergency contacts.", fontSize = 14.sp)
            Section("1. About you") {
                OutlinedTextField(name, { name = it }, label = { Text("Your name (used in the SOS message)") }, singleLine = true, modifier = Modifier.fillMaxWidth())
                OutlinedTextField(pin, { if (it.length <= 6 && it.all(Char::isDigit)) pin = it }, label = { Text("Safety PIN (4–6 digits)") },
                    singleLine = true, modifier = Modifier.fillMaxWidth(), visualTransformation = PasswordVisualTransformation(),
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.NumberPassword))
            }
            Section("2. Permissions") {
                androidx.compose.runtime.key(tick) {
                    PermRow("Microphone", "to hear distress sounds", has(Manifest.permission.RECORD_AUDIO))
                    PermRow("Location", "to put a map link in the SOS", has(Manifest.permission.ACCESS_FINE_LOCATION) || has(Manifest.permission.ACCESS_COARSE_LOCATION))
                    PermRow("SMS", "to send the SOS to your contacts", has(Manifest.permission.SEND_SMS))
                    PermRow("Notifications", "for the \"Are you safe?\" alert", has(Manifest.permission.POST_NOTIFICATIONS))
                    PermRow("Battery", "keep running with the screen off", batteryExempt())
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button({ askAll.launch(neededPermissions().filter { !has(it) }.toTypedArray()) }) { Text("Allow permissions") }
                    OutlinedButton({ askBattery(); permTick.intValue++ }) { Text("Battery") }
                }
            }
            Section("3. Emergency contacts") {
                Text("You can add them now or later in the Contacts tab.", fontSize = 13.sp, color = Color.Gray)
                ContactsEditor()
            }
            Button({
                settings.userName = name.trim(); if (pin.length >= 4) settings.pin = pin
                settings.onboarded = true; onboarded.value = true
            }, enabled = pin.length >= 4, modifier = Modifier.fillMaxWidth().height(54.dp)) { Text("Finish", fontSize = 18.sp) }
            Text("Test mode is ON: an SOS is shown in the app and no SMS is sent. Turn it off in Settings when you are ready.", fontSize = 12.sp, color = Amber)
        }
    }

    @Composable
    private fun PermRow(name: String, why: String, granted: Boolean) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) { Text(name, fontWeight = FontWeight.SemiBold); Text(why, fontSize = 12.sp, color = Color.Gray) }
            Text(if (granted) "✓ allowed" else "not allowed", color = if (granted) Ok else Amber, fontSize = 13.sp)
        }
    }

    // ------------------------------------------------------------------ main app
    @Composable
    private fun App() {
        val s by AppState.live.collectAsStateWithLifecycle()
        var tab by remember { mutableStateOf(Tab.HOME) }
        Box(Modifier.fillMaxSize()) {
            Scaffold(containerColor = Bg, bottomBar = {
                NavigationBar(containerColor = Color.White) {
                    Tab.entries.forEach { t ->
                        NavigationBarItem(selected = tab == t, onClick = { tab = t }, icon = { Icon(t.icon, null) }, label = { Text(t.label, fontSize = 11.sp) })
                    }
                }
            }) { pad ->
                Column(Modifier.fillMaxSize().padding(pad).verticalScroll(rememberScrollState()).padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    when (tab) {
                        Tab.HOME -> Home(s)
                        Tab.CONTACTS -> ContactsTab()
                        Tab.ZONES -> ZonesTab(s)
                        Tab.HISTORY -> HistoryTab()
                        Tab.SETTINGS -> SettingsTab(s.running)
                    }
                }
            }
            when {
                s.sosActive -> SosActiveOverlay(s)
                s.pendingCheckUntil != null -> CheckOverlay(s.pendingCheckUntil!!, s.checkReason ?: "")
            }
        }
    }

    @Composable
    private fun Home(s: LiveState) {
        var mode by remember { mutableStateOf(settings.mode) }
        val contacts by Store.contacts.collectAsStateWithLifecycle()
        Header(s.running)
        if (contacts.isEmpty()) Text("No emergency contacts yet: add them in the Contacts tab.", color = Amber, fontSize = 13.sp)
        Button(onClick = { if (s.running) stopProtection() else start() }, modifier = Modifier.fillMaxWidth().height(56.dp),
            colors = ButtonDefaults.buttonColors(containerColor = if (s.running) Color.DarkGray else Purple)) {
            Text(if (s.running) "Stop protection" else "Start protection", fontSize = 18.sp)
        }
        Section("Detection mode") {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(Mode.FUSED to "Fused ★", Mode.AUDIO to "Audio only", Mode.MOTION to "Motion only").forEach { (m, label) ->
                    FilterChip(selected = mode == m, enabled = !s.running, onClick = { mode = m; settings.mode = m }, label = { Text(label) })
                }
            }
            Text(modeHelp(mode), fontSize = 13.sp, color = Color.Gray)
        }
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Meter(Modifier.weight(1f), Icons.Default.GraphicEq, "Audio", s.pDistress,
                if (!s.running || mode == Mode.MOTION) "off" else if (s.voice) "voice" else "no voice",
                s.judgeMs?.let { "%.0f ms per check · %d checks".format(Locale.US, it, s.judgeCalls) } ?: "model runs only on voice",
                if (s.windowsDropped > 0) "${s.windowsDropped} windows dropped" else null)
            Meter(Modifier.weight(1f), Icons.Default.Vibration, "Motion", s.pThreatMotion,
                if (!s.running || mode == Mode.AUDIO) "off" else "sensors on",
                s.motionRateHz?.let { "sensor %.0f Hz → 50 Hz".format(Locale.US, it) } ?: "1 window per second", null)
        }
        if (s.running && (s.safeZone != null || s.lastFix != null))
            Text(listOfNotNull(s.safeZone?.let { "In safe zone \"$it\" (motion-only checks paused)" }, s.lastFix?.let { "Location: $it" }).joinToString(" · "),
                fontSize = 12.sp, color = if (s.safeZone != null) Ok else Color.Gray)
        Button(onClick = { panic() }, modifier = Modifier.fillMaxWidth().height(64.dp), shape = RoundedCornerShape(16.dp),
            colors = ButtonDefaults.buttonColors(containerColor = Danger)) { Text("SOS NOW", fontSize = 22.sp, fontWeight = FontWeight.Bold) }
        s.lastSos?.let { Text("Last SOS: $it", color = Danger, fontSize = 13.sp) }
        Section("Demo: simulate a situation") {
            Text(if (s.running) "Feeds made-up model outputs through the real alarm rules (the models are skipped). Use this to show the flow in a quiet room."
                else "Start protection first.", fontSize = 12.sp, color = Color.Gray)
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                SimButton("Strong scream", "scream", s.running, Modifier.weight(1f)); SimButton("Shout", "shout", s.running, Modifier.weight(1f))
            }
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                SimButton("Struggle", "struggle", s.running, Modifier.weight(1f)); SimButton("Shout + struggle", "shout+struggle", s.running, Modifier.weight(1f))
            }
        }
        Section("Recent events") {
            if (s.log.isEmpty()) Text("Nothing yet.", color = Color.Gray, fontSize = 13.sp)
            s.log.take(12).forEach { LogRow(it) }
        }
        Text("Prototype. Accuracy figures come from simulated streams, not from phone tests. All audio and motion are processed on the phone.",
            fontSize = 11.sp, color = Color.Gray)
    }

    @Composable
    private fun SimButton(label: String, kind: String, enabled: Boolean, mod: Modifier) =
        OutlinedButton({ simulate(kind) }, enabled = enabled, modifier = mod) { Text(label, fontSize = 12.sp) }

    private fun modeHelp(m: Mode) = when (m) {
        Mode.FUSED -> "Strong scream, or sound + struggle together → SOS at once. One sign alone → \"Are you safe?\" with a PIN countdown."
        Mode.AUDIO -> "Every audio alarm sends an SOS (comparison baseline)."
        Mode.MOTION -> "Every motion alarm sends an SOS (comparison baseline; many false alarms when walking or running)."
    }

    // ------------------------------------------------------------------ contacts
    @Composable
    private fun ContactsTab() {
        Text("Emergency contacts", fontSize = 22.sp, fontWeight = FontWeight.Bold)
        Text("Each one gets the SOS SMS with your location, and an update every few minutes until you stop the SOS.", fontSize = 13.sp, color = Color.Gray)
        Section("Contacts") { ContactsEditor() }
    }

    @Composable
    private fun ContactsEditor() {
        val contacts by Store.contacts.collectAsStateWithLifecycle()
        var name by remember { mutableStateOf("") }
        var number by remember { mutableStateOf("") }
        if (contacts.isEmpty()) Text("No contacts yet.", color = Color.Gray, fontSize = 13.sp)
        contacts.forEach { c ->
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) { Text(c.name, fontWeight = FontWeight.SemiBold); Text(c.number, fontSize = 13.sp, color = Color.Gray) }
                IconButton({ Store.setContacts(contacts - c) }) { Icon(Icons.Default.Delete, "Remove", tint = Color.Gray) }
            }
        }
        HorizontalDivider()
        OutlinedButton({ runCatching { pickContact.launch(Intent(Intent.ACTION_PICK, ContactsContract.CommonDataKinds.Phone.CONTENT_URI)) } },
            modifier = Modifier.fillMaxWidth()) { Text("Choose from phone contacts") }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            OutlinedTextField(name, { name = it }, label = { Text("Name") }, singleLine = true, modifier = Modifier.weight(1f))
            OutlinedTextField(number, { number = it }, label = { Text("Number") }, singleLine = true, modifier = Modifier.weight(1f),
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Phone))
        }
        Button({ addContact(name.trim(), number); name = ""; number = "" }, enabled = number.count(Char::isDigit) >= 5) { Text("Add") }
    }

    // ------------------------------------------------------------------ safe zones
    @Composable
    private fun ZonesTab(s: LiveState) {
        val zones by Store.zones.collectAsStateWithLifecycle()
        var name by remember { mutableStateOf("") }
        var radius by remember { mutableIntStateOf(150) }
        var msg by remember { mutableStateOf<String?>(null) }
        Text("Safe zones", fontSize = 22.sp, fontWeight = FontWeight.Bold)
        Text("Places like home or your hostel. Inside a safe zone, motion alone (running, dropping the phone) does not start a check; " +
            "sound alarms still work everywhere.", fontSize = 13.sp, color = Color.Gray)
        s.safeZone?.let { Text("You are in \"$it\" now.", color = Ok) }
        Section("Your zones") {
            if (zones.isEmpty()) Text("No safe zones yet.", color = Color.Gray, fontSize = 13.sp)
            zones.forEach { z ->
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Text(z.name, fontWeight = FontWeight.SemiBold)
                        Text("%.5f, %.5f · %.0f m".format(Locale.US, z.lat, z.lon, z.radiusM), fontSize = 12.sp, color = Color.Gray)
                    }
                    IconButton({ Store.setZones(zones - z) }) { Icon(Icons.Default.Delete, "Remove", tint = Color.Gray) }
                }
            }
        }
        Section("Add where you are now") {
            OutlinedTextField(name, { name = it }, label = { Text("Name, e.g. Home") }, singleLine = true, modifier = Modifier.fillMaxWidth())
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(100, 150, 300).forEach { r -> FilterChip(radius == r, { radius = r }, label = { Text("$r m") }) }
            }
            Button({
                msg = "Getting your location…"
                currentLocation { loc ->
                    msg = if (loc == null) "No location: allow location and turn on GPS." else {
                        Store.setZones(Store.zones.value + SafeZone(name.ifBlank { "Zone ${Store.zones.value.size + 1}" }, loc.latitude, loc.longitude, radius.toDouble()))
                        name = ""; "Saved (accuracy ±%.0f m).".format(Locale.US, loc.accuracy)
                    }
                }
            }) { Text("Add current location") }
            msg?.let { Text(it, fontSize = 12.sp, color = Color.Gray) }
        }
    }

    // ------------------------------------------------------------------ history and statistics
    @Composable
    private fun HistoryTab() {
        val st by Store.stats.collectAsStateWithLifecycle()
        val hist by Store.history.collectAsStateWithLifecycle()
        Text("History", fontSize = 22.sp, fontWeight = FontWeight.Bold)
        Section("Your statistics (this phone)") {
            val h = st.protectedSeconds / 3600.0
            StatRow("Time protected", if (h >= 1) "%.1f h".format(Locale.US, h) else "%.0f min".format(Locale.US, st.protectedSeconds / 60))
            StatRow("\"Are you safe?\" checks", "${st.checks}")
            StatRow("Checks answered \"I'm safe\" (false alarms)", "${st.checksCancelled}")
            StatRow("False alarms per hour", if (h >= 0.05) "%.2f".format(Locale.US, st.checksCancelled / h) else "–")
            StatRow("Automatic SOS", "${st.sosAutomatic}")
            StatRow("Panic-button SOS", "${st.sosPanic}")
            StatRow("Audio model checks", "${st.judgeCalls}")
            StatRow("Average check time", if (st.judgeCalls > 0) "%.0f ms".format(Locale.US, st.judgeMsTotal / st.judgeCalls) else "–")
            Text("These are real numbers from this phone, unlike the simulated test figures.", fontSize = 11.sp, color = Color.Gray)
        }
        Section("Event history (${hist.size})") {
            if (hist.isEmpty()) Text("Nothing yet.", color = Color.Gray, fontSize = 13.sp)
            hist.take(150).forEach { LogRow(it) }
            OutlinedButton({ Store.clearHistory() }) { Text("Clear history and statistics") }
        }
    }

    @Composable
    private fun StatRow(k: String, v: String) = Row { Text(k, Modifier.weight(1f), fontSize = 14.sp); Text(v, fontWeight = FontWeight.SemiBold) }

    @Composable
    private fun LogRow(e: LogEntry) = Row {
        Text(e.time, fontSize = 11.sp, color = Color.Gray, modifier = Modifier.width(96.dp))
        Text(e.text, fontSize = 12.sp, color = when (e.level) { Decision.SOS -> Danger; Decision.CHECK -> Amber; else -> Color.Black })
    }

    // ------------------------------------------------------------------ settings
    @Composable
    private fun SettingsTab(running: Boolean) {
        var name by remember { mutableStateOf(settings.userName) }
        var pin by remember { mutableStateOf(settings.pin) }
        var test by remember { mutableStateOf(settings.testMode) }
        var siren by remember { mutableStateOf(settings.siren) }
        var countdown by remember { mutableIntStateOf(settings.countdownS) }
        var follow by remember { mutableIntStateOf(settings.followUpMin) }
        var sens by remember { mutableStateOf(settings.sensitivity) }
        val tick = permTick.intValue
        Text("Settings", fontSize = 22.sp, fontWeight = FontWeight.Bold)
        if (running) Text("Stop protection to change the detection settings.", color = Amber, fontSize = 13.sp)
        Section("You") {
            OutlinedTextField(name, { name = it; settings.userName = it.trim() }, label = { Text("Your name (in the SOS message)") }, singleLine = true, modifier = Modifier.fillMaxWidth())
            OutlinedTextField(pin, { if (it.length <= 6 && it.all(Char::isDigit)) { pin = it; if (it.length >= 4) settings.pin = it } },
                label = { Text("Safety PIN (4–6 digits)") }, singleLine = true, modifier = Modifier.fillMaxWidth(),
                visualTransformation = PasswordVisualTransformation(), keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.NumberPassword))
        }
        Section("Alarm") {
            Text("Sensitivity", fontWeight = FontWeight.SemiBold)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf("standard" to "Standard", "high" to "High").forEach { (v, l) -> FilterChip(sens == v, { sens = v; settings.sensitivity = v }, enabled = !running, label = { Text(l) }) }
            }
            Text(if (sens == "high") "High: motion alone can also start a check. More checks, fewer missed events."
                else "Standard: fewer false alarms (tuned to about 1–2 per hour or less in the simulation).", fontSize = 12.sp, color = Color.Gray)
            Text("\"Are you safe?\" countdown", fontWeight = FontWeight.SemiBold)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(10, 20, 30).forEach { v -> FilterChip(countdown == v, { countdown = v; settings.countdownS = v }, enabled = !running, label = { Text("$v s") }) }
            }
            ToggleRow("Siren during an SOS", "Loud alarm sound until you stop the SOS with your PIN", siren) { siren = it; settings.siren = it }
            Text("Location updates during an SOS", fontWeight = FontWeight.SemiBold)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(0 to "Off", 2 to "Every 2 min", 5 to "Every 5 min").forEach { (v, l) -> FilterChip(follow == v, { follow = v; settings.followUpMin = v }, label = { Text(l) }) }
            }
        }
        Section("Sending") {
            ToggleRow("Test mode", if (test) "SOS is shown here, no SMS is sent" else "SOS sends a real SMS to your contacts", test, enabled = !running) {
                test = it; settings.testMode = it
                if (!it && !has(Manifest.permission.SEND_SMS)) askAll.launch(arrayOf(Manifest.permission.SEND_SMS))
            }
        }
        Section("Phone") {
            androidx.compose.runtime.key(tick) {
                PermRow("Microphone", "needed to listen", has(Manifest.permission.RECORD_AUDIO))
                PermRow("Location", "map link in the SOS, safe zones", has(Manifest.permission.ACCESS_FINE_LOCATION) || has(Manifest.permission.ACCESS_COARSE_LOCATION))
                PermRow("SMS", "send the SOS", has(Manifest.permission.SEND_SMS))
                PermRow("Battery optimisation off", "keeps protection running with the screen off", batteryExempt())
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button({ askAll.launch(neededPermissions().filter { !has(it) }.toTypedArray()) }) { Text("Allow permissions") }
                OutlinedButton({ askBattery(); permTick.intValue++ }) { Text("Battery") }
            }
        }
        Section("About") {
            Text("SheAlert prototype (FYP). Audio: YAMNet + Whisper-tiny encoder + Ridge/MLP judge, run only on voice. Motion: random forest on 68 " +
                "rotation-invariant features. Fusion: tiered rule (strong scream or sound + struggle → SOS; one sign → check). " +
                "All processing is on the phone.", fontSize = 12.sp, color = Color.Gray)
        }
    }

    @Composable
    private fun ToggleRow(title: String, sub: String, value: Boolean, enabled: Boolean = true, set: (Boolean) -> Unit) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) { Text(title); Text(sub, fontSize = 12.sp, color = Color.Gray) }
            Switch(value, set, enabled = enabled)
        }
    }

    // ------------------------------------------------------------------ shared pieces
    @Composable
    private fun Header(running: Boolean) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(44.dp).background(Purple, CircleShape), contentAlignment = Alignment.Center) { Icon(Icons.Default.Shield, null, tint = Color.White) }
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
    private fun Meter(mod: Modifier, icon: ImageVector, title: String, p: Double?, status: String, sub: String, warn: String?) {
        Card(mod, colors = CardDefaults.cardColors(containerColor = Color.White)) {
            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(icon, null, tint = Purple); Spacer(Modifier.width(6.dp))
                    Text(title, fontWeight = FontWeight.SemiBold); Spacer(Modifier.weight(1f))
                    Text(status, fontSize = 11.sp, color = Color.Gray)
                }
                val v = (p ?: 0.0).toFloat().coerceIn(0f, 1f)
                Text(p?.let { "%.2f".format(Locale.US, it) } ?: "–", fontSize = 26.sp, fontWeight = FontWeight.Bold,
                    color = if (v >= 0.7f) Danger else if (v >= 0.5f) Amber else Color.Black)
                LinearProgressIndicator(progress = { v }, modifier = Modifier.fillMaxWidth(), color = if (v >= 0.7f) Danger else if (v >= 0.5f) Amber else Purple)
                Text(sub, fontSize = 11.sp, color = Color.Gray)
                warn?.let { Text(it, fontSize = 11.sp, color = Amber) }
            }
        }
    }

    @Composable
    private fun PinBox(entered: String, onChange: (String) -> Unit, onDone: () -> Unit) =
        OutlinedTextField(entered, { if (it.length <= 6) onChange(it) }, label = { Text("PIN", color = Color.White) },
            visualTransformation = PasswordVisualTransformation(), singleLine = true,
            colors = OutlinedTextFieldDefaults.colors(focusedTextColor = Color.White, unfocusedTextColor = Color.White,
                focusedBorderColor = Color.White, unfocusedBorderColor = Color(0xFFFFCDD2), cursorColor = Color.White),
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.NumberPassword, imeAction = ImeAction.Done),
            keyboardActions = KeyboardActions(onDone = { onDone() }))

    @Composable
    private fun CheckOverlay(until: Long, reason: String) {
        var now by remember { mutableLongStateOf(SystemClock.elapsedRealtime()) }
        var entered by remember { mutableStateOf("") }
        var wrong by remember { mutableStateOf(false) }
        LaunchedEffect(until) { while (true) { now = SystemClock.elapsedRealtime(); delay(200) } }
        val left = ((until - now) / 1000).coerceAtLeast(0)
        val safe = { if (entered == settings.pin) MonitorService.cancelCheck() else wrong = true }
        Box(Modifier.fillMaxSize().background(Color(0xFF7F0000)), contentAlignment = Alignment.Center) {
            Column(Modifier.verticalScroll(rememberScrollState()).padding(28.dp), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(14.dp)) {
                Text("Are you safe?", color = Color.White, fontSize = 34.sp, fontWeight = FontWeight.Bold)
                Text("$left", color = Color.White, fontSize = 72.sp, fontWeight = FontWeight.Bold)
                Text("An SOS is sent when the countdown ends.", color = Color.White)
                Text(reason, color = Color(0xFFFFCDD2), fontSize = 12.sp)
                PinBox(entered, { entered = it; wrong = false }, safe)
                if (wrong) Text("Wrong PIN", color = Color.Yellow)
                Button(onClick = safe,
                    colors = ButtonDefaults.buttonColors(containerColor = Ok), modifier = Modifier.fillMaxWidth()) { Text("I'm safe") }
                OutlinedButton(onClick = { panic() }, modifier = Modifier.fillMaxWidth()) { Text("Send SOS now", color = Color.White) }
            }
        }
    }

    @Composable
    private fun SosActiveOverlay(s: LiveState) {
        var entered by remember { mutableStateOf("") }
        var wrong by remember { mutableStateOf(false) }
        val stop = { if (!SosController.stop(this@MainActivity, entered)) wrong = true else entered = "" }
        Box(Modifier.fillMaxSize().background(Color(0xFFB71C1C)), contentAlignment = Alignment.Center) {
            Column(Modifier.verticalScroll(rememberScrollState()).padding(28.dp), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Text("SOS ACTIVE", color = Color.White, fontSize = 38.sp, fontWeight = FontWeight.Bold)
                Text(s.sosReason ?: "", color = Color(0xFFFFCDD2), fontSize = 13.sp)
                Text(if (settings.testMode) "Test mode: the SOS was written to the event log, not sent." else
                    "Your contacts were sent an SMS with your location." + (if (settings.followUpMin > 0) " Location updates every ${settings.followUpMin} min." else ""),
                    color = Color.White, fontSize = 14.sp)
                s.lastFix?.let { Text("Last location: $it", color = Color.White, fontSize = 12.sp) }
                Text("Enter your PIN to stop the SOS.", color = Color.White)
                PinBox(entered, { entered = it; wrong = false }, stop)
                if (wrong) Text("Wrong PIN", color = Color.Yellow)
                Button(onClick = stop,
                    colors = ButtonDefaults.buttonColors(containerColor = Color.White), modifier = Modifier.fillMaxWidth()) {
                    Text("Stop SOS", color = Danger, fontWeight = FontWeight.Bold)
                }
            }
        }
    }
}
