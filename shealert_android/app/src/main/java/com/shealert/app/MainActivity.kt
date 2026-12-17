package com.shealert.app

import android.Manifest
import android.annotation.SuppressLint
import android.content.Intent
import android.content.pm.PackageManager
import android.location.Location
import android.location.LocationManager
import android.net.Uri
import android.os.Bundle
import androidx.core.splashscreen.SplashScreen.Companion.installSplashScreen
import android.os.PowerManager
import android.provider.ContactsContract
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Contacts
import androidx.compose.material.icons.rounded.History
import androidx.compose.material.icons.rounded.Home
import androidx.compose.material.icons.rounded.Place
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import kotlinx.coroutines.delay

/** Everything the screens can ask the activity to do. */
interface AppActions {
    val settings: Settings
    val permTick: Int
    fun toggleProtection(on: Boolean)
    fun sendPanic()
    fun stopSos(pin: String): Boolean
    fun runDemo(kind: String)
    fun pickContact()
    fun addContact(name: String, number: String): Boolean
    fun currentLocation(done: (Location?) -> Unit)
    fun requestPermissions()
    fun askBattery()
    fun has(p: String): Boolean
    fun batteryExempt(): Boolean
    fun call(number: String)
    fun finishOnboarding()
}

private enum class Tab(val label: String, val icon: ImageVector) {
    HOME("Home", Icons.Rounded.Home), CONTACTS("Contacts", Icons.Rounded.Contacts), ZONES("Places", Icons.Rounded.Place),
    HISTORY("Activity", Icons.Rounded.History), SETTINGS("Settings", Icons.Rounded.Settings)
}

class MainActivity : ComponentActivity(), AppActions {
    override lateinit var settings: Settings
    private val onboarded = mutableStateOf(false)
    private val tick = mutableIntStateOf(0)
    override val permTick: Int get() = tick.intValue

    private val askStart = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { r ->
        tick.intValue++
        if (r[Manifest.permission.RECORD_AUDIO] == true || has(Manifest.permission.RECORD_AUDIO)) startProtection()
        else toast("SheAlert needs the microphone to protect you")
    }
    private val askAll = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { tick.intValue++ }
    private val pick = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { r ->
        val uri = r.data?.data ?: return@registerForActivityResult
        runCatching {
            contentResolver.query(uri, arrayOf(ContactsContract.CommonDataKinds.Phone.DISPLAY_NAME, ContactsContract.CommonDataKinds.Phone.NUMBER), null, null, null)?.use { c ->
                if (c.moveToFirst()) addContact(c.getString(0) ?: "Contact", c.getString(1) ?: "")
            }
        }.onFailure { toast("Could not read that contact") }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        installSplashScreen()
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        Store.load(this)
        settings = Settings(this)
        Cloud.registerInBackground(this)
        IncomingAlerts.restore(this)
        onboarded.value = settings.onboarded
        setContent {
            SheAlertTheme {
                Crossfade(onboarded.value, animationSpec = tween(400), label = "root") { done -> if (done) App() else Onboarding(this) }
            }
        }
    }

    override fun onResume() { super.onResume(); AppState.uiVisible = true; tick.intValue++ }
    override fun onPause() { AppState.uiVisible = false; super.onPause() }

    // ------------------------------------------------------------------ AppActions
    override fun has(p: String) = checkSelfPermission(p) == PackageManager.PERMISSION_GRANTED
    override fun batteryExempt() = getSystemService(PowerManager::class.java).isIgnoringBatteryOptimizations(packageName)

    private fun needed() = listOf(Manifest.permission.RECORD_AUDIO, Manifest.permission.POST_NOTIFICATIONS,
        Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION, Manifest.permission.SEND_SMS)

    override fun toggleProtection(on: Boolean) {
        if (!on) { stopProtection(); return }
        val need = needed().filter { !has(it) && (it != Manifest.permission.SEND_SMS || !settings.testMode) }
        if (need.isEmpty()) startProtection() else askStart.launch(need.toTypedArray())
    }

    override fun sendPanic() = SosController.trigger(this, "SOS button held", panic = true)
    override fun stopSos(pin: String) = SosController.stop(this, pin)
    override fun runDemo(kind: String) { simulate(kind) }
    override fun requestPermissions() {
        val missing = needed().filter { !has(it) }
        if (missing.isNotEmpty()) askAll.launch(missing.toTypedArray())
    }

    @SuppressLint("BatteryLife")
    override fun askBattery() {
        runCatching { startActivity(Intent(android.provider.Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:$packageName"))) }
    }

    override fun pickContact() {
        runCatching { pick.launch(Intent(Intent.ACTION_PICK, ContactsContract.CommonDataKinds.Phone.CONTENT_URI)) }.onFailure { toast("No contacts app found") }
    }

    override fun addContact(name: String, number: String): Boolean {
        val n = number.filter { it.isDigit() || it == '+' }
        if (n.count(Char::isDigit) < 5) { toast("That doesn't look like a phone number"); return false }
        if (Store.contacts.value.any { it.number == n }) { toast("Already in your contacts"); return true }
        Store.setContacts(Store.contacts.value + Contact(name.ifBlank { n }, n))
        toast("${name.ifBlank { n }} added")
        return true
    }

    override fun call(number: String) { runCatching { startActivity(Intent(Intent.ACTION_DIAL, Uri.parse("tel:$number"))) } }

    override fun finishOnboarding() { settings.onboarded = true; onboarded.value = true; Cloud.registerInBackground(this) }

    @SuppressLint("MissingPermission")
    override fun currentLocation(done: (Location?) -> Unit) {
        if (!has(Manifest.permission.ACCESS_FINE_LOCATION) && !has(Manifest.permission.ACCESS_COARSE_LOCATION)) { requestPermissions(); return done(null) }
        val lm = getSystemService(LocationManager::class.java)
        val provider = listOf(LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER).firstOrNull { lm.isProviderEnabled(it) }
        val last = listOf(LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER, LocationManager.FUSED_PROVIDER)
            .mapNotNull { runCatching { lm.getLastKnownLocation(it) }.getOrNull() }.maxByOrNull { it.time }
        if (provider == null) return done(last)
        var answered = false
        val main = android.os.Handler(mainLooper)
        main.postDelayed({ if (!answered) { answered = true; done(last) } }, 10_000)
        runCatching { lm.getCurrentLocation(provider, null, mainExecutor) { if (!answered) { answered = true; done(it ?: last) } } }
            .onFailure { if (!answered) { answered = true; done(last) } }
    }

    private fun toast(t: String) = Toast.makeText(this, t, Toast.LENGTH_SHORT).show()

    // ------------------------------------------------------------------ UI
    @Composable
    private fun App() {
        val s by AppState.live.collectAsStateWithLifecycle()
        var tab by rememberSaveable { mutableStateOf(Tab.HOME) }
        val audioHist = remember { mutableStateListOf<Float>() }
        val motionHist = remember { mutableStateListOf<Float>() }
        LaunchedEffect(s.running) {
            if (!s.running) { audioHist.clear(); motionHist.clear() }
            while (s.running) {   // sample the live scores twice a second for the small graphs
                val v = AppState.live.value
                audioHist.add(if (v.voice) (v.pDistress ?: 0.0).toFloat() else 0f); if (audioHist.size > SPARK_POINTS) audioHist.removeAt(0)
                motionHist.add((v.pThreatMotion ?: 0.0).toFloat()); if (motionHist.size > SPARK_POINTS) motionHist.removeAt(0)
                delay(500)
            }
        }
        Box(Modifier.fillMaxSize()) {
            Scaffold(containerColor = MaterialTheme.colorScheme.background, bottomBar = {
                NavigationBar(containerColor = MaterialTheme.colorScheme.surface, tonalElevation = 0.dp) {
                    Tab.entries.forEach { t ->
                        NavigationBarItem(selected = tab == t, onClick = { tab = t }, icon = { Icon(t.icon, t.label) },
                            label = { Text(t.label, fontSize = 11.sp) },
                            colors = NavigationBarItemDefaults.colors(indicatorColor = MaterialTheme.colorScheme.primaryContainer,
                                selectedIconColor = MaterialTheme.colorScheme.primary, selectedTextColor = MaterialTheme.colorScheme.primary))
                    }
                }
            }) { pad ->
                AnimatedContent(tab, Modifier.padding(pad), label = "tabs", transitionSpec = {
                    val dir = if (targetState.ordinal > initialState.ordinal) 1 else -1
                    (fadeIn(tween(240)) + slideInHorizontally(tween(240)) { dir * it / 10 }) togetherWith fadeOut(tween(120))
                }) { t ->
                    Column(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background).verticalScroll(rememberScrollState())
                        .padding(horizontal = 18.dp, vertical = 12.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
                        when (t) {
                            Tab.HOME -> HomeScreen(s, this@MainActivity, audioHist, motionHist) { tab = Tab.HISTORY }
                            Tab.CONTACTS -> ContactsScreen(this@MainActivity)
                            Tab.ZONES -> ZonesScreen(s, this@MainActivity)
                            Tab.HISTORY -> HistoryScreen()
                            Tab.SETTINGS -> SettingsScreen(s.running, this@MainActivity)
                        }
                    }
                }
            }
            AlertLayer(s, this@MainActivity)
        }
    }
}
