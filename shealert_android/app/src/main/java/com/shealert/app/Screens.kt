package com.shealert.app

import kotlinx.coroutines.withContext
import kotlinx.coroutines.launch
import kotlinx.coroutines.Dispatchers
import androidx.compose.runtime.rememberCoroutineScope
import android.Manifest
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AccessTime
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.BatteryChargingFull
import androidx.compose.material.icons.rounded.Call
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Contacts
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.DirectionsRun
import androidx.compose.material.icons.rounded.ExpandLess
import androidx.compose.material.icons.rounded.ExpandMore
import androidx.compose.material.icons.rounded.GppGood
import androidx.compose.material.icons.rounded.GraphicEq
import androidx.compose.material.icons.rounded.Hearing
import androidx.compose.material.icons.rounded.History
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.Map
import androidx.compose.material.icons.rounded.Mic
import androidx.compose.material.icons.rounded.MyLocation
import androidx.compose.material.icons.rounded.Notifications
import androidx.compose.material.icons.rounded.NotificationsActive
import androidx.compose.material.icons.rounded.Person
import androidx.compose.material.icons.rounded.PersonAdd
import androidx.compose.material.icons.rounded.Place
import androidx.compose.material.icons.rounded.Science
import androidx.compose.material.icons.rounded.Sensors
import androidx.compose.material.icons.rounded.Shield
import androidx.compose.material.icons.rounded.Sms
import androidx.compose.material.icons.rounded.Speed
import androidx.compose.material.icons.rounded.Timer
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material.icons.rounded.Vibration
import androidx.compose.material.icons.rounded.VolumeUp
import androidx.compose.material.icons.rounded.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.compose.ui.res.painterResource
import java.util.Calendar
import java.util.Locale

val AUDIO_LINE = Config.TIERED_STANDARD.medium.threshold.toFloat()   // medium sound line (smoothed p), shown on the graph
const val MOTION_LINE = 0.95f   // motion operating point

// ====================================================================== HOME

@Composable
fun HomeScreen(s: LiveState, a: AppActions, audioHist: List<Float>, motionHist: List<Float>, openHistory: () -> Unit) {
    var mode by remember { mutableStateOf(a.settings.mode) }
    val contacts by Store.contacts.collectAsStateWithLifecycle()
    val name = a.settings.userName

    // greeting + mode badge
    Row(verticalAlignment = Alignment.CenterVertically) {
        SheAlertLogo(38.dp); Spacer(Modifier.width(12.dp))
        Column(Modifier.weight(1f)) {
            val h = Calendar.getInstance().get(Calendar.HOUR_OF_DAY)
            Muted((if (h < 5) "Hello" else if (h < 12) "Good morning" else if (h < 17) "Good afternoon" else "Good evening") + if (name.isNotBlank()) ", $name" else "", size = 14)
            Wordmark(24.sp)
        }
        if (a.settings.testMode) StatusPill("Test mode", Brand.Warn, Icons.Rounded.Science) else StatusPill("Live", Brand.Ok)
    }

    val incoming by IncomingAlerts.all.collectAsStateWithLifecycle()
    activeIncoming(incoming, System.currentTimeMillis())?.let { IncomingBanner(it) }

    HeroShield(s, mode, a)

    if (contacts.isEmpty()) Surface(shape = MaterialTheme.shapes.medium, color = Brand.Warn.copy(alpha = 0.12f), modifier = Modifier.fillMaxWidth()) {
        Row(Modifier.padding(14.dp), verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Rounded.Warning, null, tint = Brand.Warn); Spacer(Modifier.width(10.dp))
            Text("Add an emergency contact so an SOS reaches someone.", fontSize = 13.sp, color = Brand.Warn, modifier = Modifier.weight(1f))
        }
    }

    // SOS
    HoldButton(Modifier.fillMaxWidth().height(78.dp), colors = listOf(Brand.Rose, Brand.Danger), onDone = { a.sendPanic() }) { p ->
        Row(Modifier.fillMaxSize().padding(horizontal = 20.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(44.dp).clip(CircleShape).background(Color.White.copy(alpha = 0.2f)), contentAlignment = Alignment.Center) {
                Icon(Icons.Rounded.NotificationsActive, null, tint = Color.White, modifier = Modifier.scale(breathing(true, 0.08f, 700)))
            }
            Spacer(Modifier.width(14.dp))
            Column {
                Text(if (p > 0f) "Keep holding…" else "Hold for SOS", color = Color.White, fontSize = 20.sp, fontWeight = FontWeight.Bold)
                Text(if (contacts.isEmpty()) "Sends your location (no contacts yet)" else "Sends your location to ${contacts.size} contact${if (contacts.size > 1) "s" else ""}",
                    color = Color.White.copy(alpha = 0.85f), fontSize = 12.sp)
            }
        }
    }
    s.lastSos?.let { Muted("Last SOS · $it", size = 12) }

    // mode
    SectionCard(title = "Detection mode", icon = Icons.Rounded.Tune) {
        Segmented(listOf(Mode.FUSED to "Smart ★", Mode.AUDIO to "Sound", Mode.MOTION to "Motion"), mode, enabled = !s.running) { mode = it; a.settings.mode = it }
        AnimatedContent(mode, transitionSpec = { fadeIn(tween(220)) togetherWith fadeOut(tween(120)) }, label = "modehelp") { m ->
            Muted(when (m) {
                Mode.FUSED -> "Recommended. Every alarm first asks \"Are you safe?\". A strong scream, or sound and struggle together, gives only ${ConfirmFirst.STRONG_COUNTDOWN_S} s to answer; one sign alone gives your full countdown."
                Mode.AUDIO -> "Sound only: every sound alarm asks \"Are you safe?\" first. Used to compare with Smart mode."
                Mode.MOTION -> "Motion only: every motion alarm asks \"Are you safe?\" first. Many false alarms when walking or running."
            })
        }
        if (s.running) Muted("Stop protection to change the mode.", size = 12)
    }

    // live signals
    Row(Modifier.height(IntrinsicSize.Min), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        SignalCard(Modifier.weight(1f), Icons.Rounded.GraphicEq, "Sound", s.pDistress, audioHist, AUDIO_LINE,
            on = s.running && mode != Mode.MOTION,
            status = if (!s.running || mode == Mode.MOTION) "Off" else if (s.voice) "Voice heard" else "Quiet",
            foot = s.judgeMs?.let { "%.0f ms per check".format(Locale.US, it) } ?: "Checks only when someone speaks")
        SignalCard(Modifier.weight(1f), Icons.Rounded.Vibration, "Motion", s.pThreatMotion, motionHist, MOTION_LINE,
            on = s.running && mode != Mode.AUDIO,
            status = if (!s.running || mode == Mode.AUDIO) "Off" else if (s.motionInHand) "Paused" else "Sensing",
            foot = if (s.running && s.motionInHand) "Not used while the phone is in use; sound still protects you"
                else s.motionRateHz?.let { "Sensors at %.0f Hz".format(Locale.US, it) } ?: "One reading per second",
            paused = s.running && s.motionInHand)
    }

    DemoCard(s.running, a)

    SectionCard(title = "Recent activity", icon = Icons.Rounded.History, trailing = { TextButton(openHistory) { Text("See all") } }) {
        if (s.log.isEmpty()) Muted("Nothing yet. Start protection to begin.")
        val items = s.log.take(4)
        items.forEachIndexed { i, e -> TimelineRow(e, last = i == items.lastIndex) }
    }
    Muted("Prototype for a final-year project. The accuracy figures come from simulated recordings, not phone tests. Sound and motion are processed on this phone only.", size = 11)
    BottomGap()
}

/** Someone who linked this phone has an active SOS: a red banner that opens their alert. */
@Composable
private fun IncomingBanner(st: IncomingState) {
    val ctx = androidx.compose.ui.platform.LocalContext.current
    val a = st.alert
    Surface(shape = MaterialTheme.shapes.large, color = Brand.Danger, modifier = Modifier.fillMaxWidth().clickable {
        ctx.startActivity(android.content.Intent(ctx, IncomingAlertActivity::class.java).putExtra(IncomingAlerts.EXTRA_UID, a.senderUid)
            .addFlags(android.content.Intent.FLAG_ACTIVITY_NEW_TASK))
    }) {
        Row(Modifier.padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(40.dp).clip(CircleShape).background(Color.White.copy(alpha = 0.2f)), contentAlignment = Alignment.Center) {
                Icon(Icons.Rounded.Warning, null, tint = Color.White, modifier = Modifier.scale(breathing(true, 0.1f, 600)))
            }
            Spacer(Modifier.width(12.dp))
            Column(Modifier.weight(1f)) {
                Text("${if (a.test) "TEST · " else ""}${a.senderName.ifBlank { "Someone" }} may be in danger", color = Color.White, fontWeight = FontWeight.Bold)
                Text("SOS at ${a.time} · tap to see where", color = Color.White.copy(alpha = 0.85f), fontSize = 13.sp)
            }
        }
    }
}

@Composable
private fun HeroShield(s: LiveState, mode: Mode, a: AppActions) {
    val on = s.running
    val bg = if (on) brandBrush()
    else Brush.verticalGradient(listOf(MaterialTheme.colorScheme.surface, MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.55f)))
    val fg = if (on) Color.White else MaterialTheme.colorScheme.onSurface
    Box(Modifier.fillMaxWidth().clip(RoundedCornerShape(28.dp)).background(bg)
        .border(1.dp, if (on) Color.Transparent else MaterialTheme.colorScheme.outlineVariant, RoundedCornerShape(28.dp))
        .padding(vertical = 22.dp, horizontal = 16.dp)) {
        Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Box(Modifier.size(196.dp), contentAlignment = Alignment.Center) {
                PulsingRings(Color.White, on, Modifier.fillMaxSize())
                val sc = breathing(on, 0.035f)
                Box(Modifier.size(122.dp).scale(sc).clip(CircleShape)
                    .background(if (on) Brush.linearGradient(listOf(Color.White.copy(alpha = 0.18f), Color.White.copy(alpha = 0.18f))) else brandBrush())
                    .border(3.dp, if (on) Color.White.copy(alpha = 0.55f) else MaterialTheme.colorScheme.primaryContainer, CircleShape)
                    .clickable { a.toggleProtection(!on) }, contentAlignment = Alignment.Center) {
                    Crossfade(on, label = "shield") { o -> Icon(painterResource(R.drawable.ic_stat_shealert), if (o) "Stop protection" else "Start protection",
                        tint = Color.White, modifier = Modifier.size(62.dp)) }
                }
            }
            AnimatedContent(on, transitionSpec = { fadeIn(tween(300)) togetherWith fadeOut(tween(150)) }, label = "herotitle") { o ->
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Text(if (o) "You're protected" else "Protection is off", style = MaterialTheme.typography.headlineSmall, color = fg)
                    Text(if (o) "Tap the shield to stop" else "Tap the shield to start", fontSize = 13.sp, color = fg.copy(alpha = 0.75f))
                }
            }
            AnimatedVisibility(on, enter = fadeIn() + expandVertically(), exit = fadeOut() + shrinkVertically()) {
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.padding(top = 4.dp)) {
                    if (mode != Mode.MOTION) StatusPill(if (s.voice) "Voice heard" else "Listening", Color.White, Icons.Rounded.Mic)
                    if (mode != Mode.AUDIO) StatusPill("Motion", Color.White, Icons.Rounded.Sensors)
                    s.safeZone?.let { StatusPill(it, Color.White, Icons.Rounded.Place) }
                }
            }
        }
    }
}

@Composable
private fun SignalCard(mod: Modifier, icon: ImageVector, title: String, p: Double?, hist: List<Float>, line: Float, on: Boolean, status: String, foot: String,
                       paused: Boolean = false) {
    val v by animateFloatAsState((p ?: 0.0).toFloat().coerceIn(0f, 1f), tween(400), label = "sig")
    val c = when { !on || paused -> MaterialTheme.colorScheme.onSurfaceVariant; v >= line -> Brand.Danger; v >= line - 0.12f -> Brand.Warn; else -> MaterialTheme.colorScheme.primary }
    SectionCard(mod.fillMaxHeight()) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            IconBadge(icon, c, 30.dp); Spacer(Modifier.width(8.dp))
            Text(title, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
        }
        Row(verticalAlignment = Alignment.Bottom) {
            Text(if (p == null || !on) "–" else "%.2f".format(Locale.US, v), fontSize = 28.sp, fontWeight = FontWeight.Bold, color = c)
            Spacer(Modifier.width(6.dp))
            Text(status, fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(bottom = 6.dp), maxLines = 1)
        }
        Sparkline(if (on) hist else emptyList(), c, Modifier.fillMaxWidth().height(44.dp), threshold = line)
        Muted(foot, size = 11)
    }
}

@Composable
private fun DemoCard(running: Boolean, a: AppActions) {
    var open by remember { mutableStateOf(false) }
    SectionCard(title = "Demo mode", icon = Icons.Rounded.Science, trailing = {
        IconButton({ open = !open }) { Icon(if (open) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore, if (open) "Hide demo" else "Show demo") }
    }) {
        AnimatedVisibility(open, enter = fadeIn() + expandVertically(), exit = fadeOut() + shrinkVertically()) {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Muted(if (running) "Sends made-up model scores through the real alarm rules, so you can show each path in a quiet room."
                    else "Start protection first.", size = 12)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    DemoButton("Strong scream", Icons.Rounded.VolumeUp, "scream", running, a, Modifier.weight(1f))
                    DemoButton("Shout", Icons.Rounded.Hearing, "shout", running, a, Modifier.weight(1f))
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    DemoButton("Struggle", Icons.Rounded.DirectionsRun, "struggle", running, a, Modifier.weight(1f))
                    DemoButton("Shout + struggle", Icons.Rounded.Warning, "shout+struggle", running, a, Modifier.weight(1f))
                }
                // the pocket case: lock the phone after tapping; the check then rings and opens over the lock screen
                DemoButton("Shout in 10 s (lock the phone)", Icons.Rounded.AccessTime, "shout@10", running, a, Modifier.fillMaxWidth())
            }
        }
        if (!open) Muted("Simulate a scream, a shout or a struggle.", size = 12)
    }
}

@Composable
private fun DemoButton(label: String, icon: ImageVector, kind: String, enabled: Boolean, a: AppActions, mod: Modifier) =
    OutlinedButton({ a.runDemo(kind) }, enabled = enabled, modifier = mod, shape = RoundedCornerShape(14.dp)) {
        Icon(icon, null, modifier = Modifier.size(16.dp)); Spacer(Modifier.width(6.dp)); Text(label, fontSize = 12.sp, maxLines = 1)
    }

@Composable
fun TimelineRow(e: LogEntry, last: Boolean) {
    val c = when (e.level) { Decision.SOS -> Brand.Danger; Decision.CHECK -> Brand.Warn; else -> MaterialTheme.colorScheme.primary.copy(alpha = 0.6f) }
    Row(Modifier.fillMaxWidth().height(IntrinsicSize.Min)) {
        Column(Modifier.width(18.dp).fillMaxHeight(), horizontalAlignment = Alignment.CenterHorizontally) {
            Spacer(Modifier.height(5.dp))
            Box(Modifier.size(10.dp).clip(CircleShape).background(c))
            if (!last) Box(Modifier.width(2.dp).weight(1f).background(MaterialTheme.colorScheme.outlineVariant))
        }
        Spacer(Modifier.width(10.dp))
        Column(Modifier.padding(bottom = if (last) 0.dp else 12.dp)) {
            Text(e.text, fontSize = 13.sp, lineHeight = 18.sp, color = if (e.level == Decision.NONE) MaterialTheme.colorScheme.onSurface else c,
                fontWeight = if (e.level == Decision.NONE) FontWeight.Normal else FontWeight.Medium, maxLines = 4, overflow = TextOverflow.Ellipsis)
            Muted(e.time, size = 11)
        }
    }
}

// ====================================================================== CONTACTS

@Composable
fun ContactsScreen(a: AppActions) {
    val contacts by Store.contacts.collectAsStateWithLifecycle()
    var adding by remember { mutableStateOf(false) }
    var removing by remember { mutableStateOf<Contact?>(null) }
    var linking by remember { mutableStateOf<Contact?>(null) }
    var unlinking by remember { mutableStateOf<Contact?>(null) }
    val scope = rememberCoroutineScope()
    val ctx = androidx.compose.ui.platform.LocalContext.current
    fun update(c: Contact, uid: String?) = Store.setContacts(Store.contacts.value.map { if (it == c) it.copy(linkedUid = uid) else it })
    ScreenTitle("Contacts", "The people who get your SOS")
    SectionCard {
        if (contacts.isEmpty()) EmptyState(Icons.Rounded.Contacts, "No contacts yet", "Add at least one person you trust. They get an SMS with your location if you need help.")
        contacts.forEachIndexed { i, c ->
            Row(verticalAlignment = Alignment.CenterVertically) {
                Avatar(c.name); Spacer(Modifier.width(12.dp))
                Column(Modifier.weight(1f)) {
                    Text(c.name, fontWeight = FontWeight.SemiBold); Muted(c.number, size = 13)
                    LinkChip(c, onLink = { linking = c }, onUnlink = { unlinking = c })
                }
                IconButton({ a.call(c.number) }) { Icon(Icons.Rounded.Call, "Call ${c.name}", tint = Brand.Ok) }
                IconButton({ removing = c }) { Icon(Icons.Rounded.DeleteOutline, "Remove ${c.name}", tint = MaterialTheme.colorScheme.onSurfaceVariant) }
            }
            if (i < contacts.lastIndex) Box(Modifier.fillMaxWidth().height(1.dp).background(MaterialTheme.colorScheme.outlineVariant))
        }
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Button({ a.pickContact() }, Modifier.weight(1f), shape = RoundedCornerShape(14.dp)) {
                Icon(Icons.Rounded.Contacts, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text("From phone")
            }
            OutlinedButton({ adding = true }, Modifier.weight(1f), shape = RoundedCornerShape(14.dp)) {
                Icon(Icons.Rounded.PersonAdd, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text("Type number")
            }
        }
    }
    SectionCard(title = "What they receive", icon = Icons.Rounded.Sms) {
        InfoRow(Icons.Rounded.Sms, "An SMS at once", "Your name, what happened and the time")
        InfoRow(Icons.Rounded.NotificationsActive, "An alarm in their SheAlert app", "If their app is linked: a full-screen alarm with your live location, even on silent")
        InfoRow(Icons.Rounded.Map, "Your location", "A Google Maps link to where you are")
        InfoRow(Icons.Rounded.MyLocation, "Location updates", if (a.settings.followUpMin > 0) "Every ${a.settings.followUpMin} minutes until you stop the SOS" else "Off (turn on in Settings)")
    }
    ReceiveAlertsCard(a.permTick)
    BottomGap()
    if (adding) AddContactDialog(onDismiss = { adding = false }) { n, num -> if (a.addContact(n, num)) adding = false }
    linking?.let { c -> LinkAppDialog(c, onDismiss = { linking = null }) { uid, theirName ->
        Store.setContacts(linkContact(Store.contacts.value, c, uid)); linking = null
        android.widget.Toast.makeText(ctx, "Linked to the SheAlert app of ${theirName.ifBlank { c.name }}", android.widget.Toast.LENGTH_LONG).show()
    } }
    unlinking?.let { c ->
        ConfirmDialog("Unlink ${c.name}'s app?", "${c.name} will still get your SMS, but your SOS will no longer ring in their app.", "Unlink", onConfirm = {
            unlinking = null
            val uid = c.linkedUid
            update(c, null)
            if (uid != null) Cloud.unlinkLater(ctx, uid)
        }, onDismiss = { unlinking = null })
    }
    removing?.let { c ->
        ConfirmDialog("Remove ${c.name}?", "${c.name} will no longer get your SOS messages.", "Remove", onConfirm = {
            Store.setContacts(Store.contacts.value - c); removing = null
            c.linkedUid?.let { uid -> Cloud.unlinkLater(ctx, uid) } }, onDismiss = { removing = null })
    }
}

@Composable
fun AddContactDialog(onDismiss: () -> Unit, onSave: (String, String) -> Unit) {
    var name by remember { mutableStateOf("") }
    var number by remember { mutableStateOf("") }
    AlertDialog(onDismissRequest = onDismiss, icon = { Icon(Icons.Rounded.PersonAdd, null) }, title = { Text("Add a contact") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                OutlinedTextField(name, { name = it }, label = { Text("Name") }, singleLine = true, leadingIcon = { Icon(Icons.Rounded.Person, null) })
                OutlinedTextField(number, { number = it }, label = { Text("Phone number") }, singleLine = true, leadingIcon = { Icon(Icons.Rounded.Call, null) },
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Phone))
            }
        },
        confirmButton = { Button({ onSave(name.trim(), number) }, enabled = number.count(Char::isDigit) >= 5) { Text("Save") } },
        dismissButton = { TextButton(onDismiss) { Text("Cancel") } })
}

@Composable
fun ConfirmDialog(title: String, text: String, confirm: String, onConfirm: () -> Unit, onDismiss: () -> Unit) =
    AlertDialog(onDismissRequest = onDismiss, title = { Text(title) }, text = { Text(text) },
        confirmButton = { Button(onConfirm, colors = ButtonDefaults.buttonColors(containerColor = Brand.Danger)) { Text(confirm) } },
        dismissButton = { TextButton(onDismiss) { Text("Cancel") } })

// ====================================================================== SAFE ZONES

@Composable
fun ZonesScreen(s: LiveState, a: AppActions) {
    val zones by Store.zones.collectAsStateWithLifecycle()
    var adding by remember { mutableStateOf(false) }
    var removing by remember { mutableStateOf<SafeZone?>(null) }
    ScreenTitle("Safe zones", "Places like home or your hostel")
    AnimatedVisibility(s.safeZone != null) {
        Surface(shape = MaterialTheme.shapes.medium, color = Brand.Ok.copy(alpha = 0.12f), modifier = Modifier.fillMaxWidth()) {
            Row(Modifier.padding(14.dp), verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Rounded.CheckCircle, null, tint = Brand.Ok); Spacer(Modifier.width(10.dp))
                Text("You're in \"${s.safeZone ?: ""}\". Motion alone won't start a check here.", color = Brand.Ok, fontSize = 13.sp)
            }
        }
    }
    SectionCard {
        if (zones.isEmpty()) EmptyState(Icons.Rounded.Place, "No safe zones yet", "Inside a safe zone, running or dropping the phone does not start a check. Sound alarms still work everywhere.")
        zones.forEachIndexed { i, z ->
            Row(verticalAlignment = Alignment.CenterVertically) {
                IconBadge(Icons.Rounded.Place, if (s.safeZone == z.name) Brand.Ok else MaterialTheme.colorScheme.primary, 44.dp); Spacer(Modifier.width(12.dp))
                Column(Modifier.weight(1f)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(z.name, fontWeight = FontWeight.SemiBold)
                        if (s.safeZone == z.name) { Spacer(Modifier.width(8.dp)); StatusPill("You're here", Brand.Ok) }
                    }
                    Muted("%.0f m around %.4f, %.4f".format(Locale.US, z.radiusM, z.lat, z.lon), size = 12)
                }
                IconButton({ removing = z }) { Icon(Icons.Rounded.DeleteOutline, "Remove ${z.name}", tint = MaterialTheme.colorScheme.onSurfaceVariant) }
            }
            if (i < zones.lastIndex) Box(Modifier.fillMaxWidth().height(1.dp).background(MaterialTheme.colorScheme.outlineVariant))
        }
        Button({ adding = true }, Modifier.fillMaxWidth(), shape = RoundedCornerShape(14.dp)) {
            Icon(Icons.Rounded.MyLocation, null, Modifier.size(18.dp)); Spacer(Modifier.width(8.dp)); Text("Add where I am now")
        }
    }
    SectionCard(title = "How safe zones work", icon = Icons.Rounded.Info) {
        Muted("The phone checks its location about once a minute. Inside a zone, a motion alarm on its own is ignored, because running or dropping the phone at home is common. A scream, or sound and struggle together, still raise the alarm.")
    }
    BottomGap()
    if (adding) AddZoneDialog(a) { adding = false }
    removing?.let { z ->
        ConfirmDialog("Remove ${z.name}?", "Motion alarms will work normally at this place again.", "Remove",
            onConfirm = { Store.setZones(Store.zones.value - z); removing = null }, onDismiss = { removing = null })
    }
}

@Composable
private fun AddZoneDialog(a: AppActions, onClose: () -> Unit) {
    var name by remember { mutableStateOf("") }
    var radius by remember { mutableIntStateOf(150) }
    var busy by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf<String?>(null) }
    AlertDialog(onDismissRequest = { if (!busy) onClose() }, icon = { Icon(Icons.Rounded.Place, null) }, title = { Text("New safe zone") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                OutlinedTextField(name, { name = it }, label = { Text("Name, e.g. Home") }, singleLine = true)
                Text("Size", fontWeight = FontWeight.Medium)
                Segmented(listOf(100 to "100 m", 150 to "150 m", 300 to "300 m"), radius) { radius = it }
                Muted("Uses your current location.", size = 12)
                error?.let { Text(it, color = Brand.Danger, fontSize = 13.sp) }
            }
        },
        confirmButton = {
            Button({
                busy = true; error = null
                a.currentLocation { loc ->
                    busy = false
                    if (loc == null) error = "Could not get your location. Turn on location and try again."
                    else {
                        Store.setZones(Store.zones.value + SafeZone(name.trim().ifBlank { "Zone ${Store.zones.value.size + 1}" }, loc.latitude, loc.longitude, radius.toDouble()))
                        onClose()
                    }
                }
            }, enabled = !busy) {
                if (busy) { CircularProgressIndicator(Modifier.size(16.dp), color = Color.White, strokeWidth = 2.dp); Spacer(Modifier.width(8.dp)); Text("Locating…") }
                else Text("Save")
            }
        },
        dismissButton = { TextButton(onClose, enabled = !busy) { Text("Cancel") } })
}

// ====================================================================== HISTORY

@Composable
fun HistoryScreen() {
    val st by Store.stats.collectAsStateWithLifecycle()
    val hist by Store.history.collectAsStateWithLifecycle()
    var clearing by remember { mutableStateOf(false) }
    ScreenTitle("Activity", "Measured on this phone")
    val h = st.protectedSeconds / 3600.0
    val tiles = listOf(
        Triple(Icons.Rounded.Timer, if (h >= 1) "%.1f h".format(Locale.US, h) else "%.0f min".format(Locale.US, st.protectedSeconds / 60), "Time protected"),
        Triple(Icons.Rounded.Notifications, "${st.checks}", "Safety checks"),
        Triple(Icons.Rounded.CheckCircle, "${st.checksCancelled}", "False alarms"),
        Triple(Icons.Rounded.Speed, if (h >= 0.05) "%.2f".format(Locale.US, st.checksCancelled / h) else "–", "False alarms / hour"),
        Triple(Icons.Rounded.NotificationsActive, "${st.sosAutomatic}", "Automatic SOS"),
        Triple(Icons.Rounded.Warning, "${st.sosPanic}", "SOS button"),
        Triple(Icons.Rounded.GraphicEq, "${st.judgeCalls}", "Sound checks"),
        Triple(Icons.Rounded.AccessTime, if (st.judgeCalls > 0) "%.0f ms".format(Locale.US, st.judgeMsTotal / st.judgeCalls) else "–", "Time per check"),
    )
    tiles.chunked(2).forEach { row ->
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) { row.forEach { (i, v, l) -> StatTile(i, v, l, Modifier.weight(1f)) } }
    }
    Muted("A false alarm is a check you answered with \"I'm safe\". These are real numbers from this phone.", size = 12)
    SectionCard(title = "Timeline", icon = Icons.Rounded.History, trailing = { if (hist.isNotEmpty()) TextButton({ clearing = true }) { Text("Clear") } }) {
        if (hist.isEmpty()) EmptyState(Icons.Rounded.History, "No activity yet", "Alarms, checks and SOS messages appear here.")
        val items = hist.take(150)
        items.forEachIndexed { i, e -> TimelineRow(e, last = i == items.lastIndex) }
    }
    BottomGap()
    if (clearing) ConfirmDialog("Clear history?", "This deletes the timeline and resets the statistics on this phone.", "Clear",
        onConfirm = { Store.clearHistory(); clearing = false }, onDismiss = { clearing = false })
}

@Composable
private fun StatTile(icon: ImageVector, value: String, label: String, mod: Modifier) {
    Surface(mod, shape = MaterialTheme.shapes.large, color = MaterialTheme.colorScheme.surface, border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            IconBadge(icon, MaterialTheme.colorScheme.primary, 34.dp)
            AnimatedContent(value, transitionSpec = { fadeIn(tween(250)) togetherWith fadeOut(tween(120)) }, label = "stat") { v ->
                Text(v, fontSize = 24.sp, fontWeight = FontWeight.Bold)
            }
            Muted(label, size = 12)
        }
    }
}

// ====================================================================== SETTINGS

@Composable
fun SettingsScreen(running: Boolean, a: AppActions) {
    val set = a.settings
    var name by remember { mutableStateOf(set.userName) }
    var test by remember { mutableStateOf(set.testMode) }
    var siren by remember { mutableStateOf(set.siren) }
    var diary by remember { mutableStateOf(set.scoreDiary) }
    var screamRings by remember { mutableStateOf(set.screamRings) }
    var countdown by remember { mutableIntStateOf(set.countdownS) }
    var follow by remember { mutableIntStateOf(set.followUpMin) }
    var sens by remember { mutableStateOf(set.sensitivity) }
    var changingPin by remember { mutableStateOf(false) }
    val tick = a.permTick
    ScreenTitle("Settings")

    SectionCard(title = "Profile", icon = Icons.Rounded.Person) {
        OutlinedTextField(name, { name = it; set.userName = it.trim() }, label = { Text("Your name (in the SOS message)") }, singleLine = true, modifier = Modifier.fillMaxWidth())
        InfoRow(Icons.Rounded.Lock, "Safety PIN", "Stops an alarm. Keep it secret.") { TextButton({ changingPin = true }) { Text("Change") } }
    }

    SectionCard(title = "Detection", icon = Icons.Rounded.Tune) {
        if (running) Muted("Stop protection to change these.", size = 12)
        Text("Sensitivity", fontWeight = FontWeight.Medium)
        Segmented(listOf("standard" to "Standard ★", "high" to "High"), sens, enabled = !running) { sens = it; set.sensitivity = it }
        Muted(if (sens == "high") "A struggle or a fall in your pocket also asks \"Are you safe?\", even without a sound. More checks: walking or stairs can start one."
            else "Recommended. A distress shout, or a shout with a struggle, asks \"Are you safe?\". Movement alone (walking, stairs) never does.", size = 12)
        Text("\"Are you safe?\" countdown", fontWeight = FontWeight.Medium)
        Segmented(Defaults.COUNTDOWN_CHOICES.map { it to "$it s" }, countdown, enabled = !running) { countdown = it; set.countdownS = it }
        Muted("Every automatic alarm rings and vibrates, and asks first. A strong sign gives at most ${ConfirmFirst.STRONG_COUNTDOWN_S} s; no answer sends the SOS.", size = 12)
        SwitchRow(Icons.Rounded.Science, "Scream check rings (test)", if (screamRings) "A scream asks \"Are you safe?\" (30 s)"
            else "Record only: screams are listed in Activity, nothing rings", screamRings, enabled = !running) { screamRings = it; set.screamRings = it }
        SwitchRow(Icons.Rounded.Science, "Score diary", if (diary) "Keeps detector scores (numbers only, no audio) for 14 days to tune alarms"
            else "Off: no scores are kept", diary, enabled = !running) { diary = it; set.scoreDiary = it }
    }

    SectionCard(title = "When an SOS is sent", icon = Icons.Rounded.NotificationsActive) {
        SwitchRow(Icons.Rounded.VolumeUp, "Siren", "A loud alarm until you enter your PIN", siren) { siren = it; set.siren = it }
        Text("Location updates", fontWeight = FontWeight.Medium)
        Segmented(listOf(0 to "Off", 2 to "Every 2 min", 5 to "Every 5 min"), follow) { follow = it; set.followUpMin = it }
        SwitchRow(Icons.Rounded.Science, "Test mode", if (test) "SOS is shown in the app; no SMS is sent" else "SOS sends real SMS messages", test, enabled = !running) {
            test = it; set.testMode = it
            if (!it && !a.has(Manifest.permission.SEND_SMS)) a.requestPermissions()
        }
    }

    SectionCard(title = "Permissions", icon = Icons.Rounded.Lock) {
        PermissionList(a, tick)
    }

    SectionCard(title = "About", icon = Icons.Rounded.Info) {
        Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(6.dp)) {
            AnimatedLogo(64.dp)
            Wordmark(24.sp)
            Tagline(fontSize = 13.sp)
            Muted("Version ${BuildConfig.VERSION_NAME}", size = 11)
        }
        Muted("SheAlert prototype · final-year project.\n\nSound: YAMNet and a Whisper-tiny encoder feed a Ridge + MLP judge, which runs only when someone speaks. " +
            "Motion: a random forest on 68 orientation-free features. Smart mode combines both. Every automatic alarm rings and asks \"Are you safe?\" first: a strong sign gives ${ConfirmFirst.STRONG_COUNTDOWN_S} s to answer, one sign alone your full countdown. No answer sends the SOS; stopping an SOS with your PIN texts your contacts that you are safe.\n\n" +
            "Everything is processed on this phone. No sound is recorded or uploaded.", size = 12)
    }
    BottomGap()
    if (changingPin) ChangePinDialog(set) { changingPin = false }
}

@Composable
fun PermissionList(a: AppActions, tick: Int) = androidx.compose.runtime.key(tick) {
    val rows = listOf(
        Triple(Icons.Rounded.Mic, "Microphone", a.has(Manifest.permission.RECORD_AUDIO)),
        Triple(Icons.Rounded.Place, "Location", a.has(Manifest.permission.ACCESS_FINE_LOCATION) || a.has(Manifest.permission.ACCESS_COARSE_LOCATION)),
        Triple(Icons.Rounded.Sms, "SMS", a.has(Manifest.permission.SEND_SMS)),
        Triple(Icons.Rounded.Notifications, "Notifications", a.has(Manifest.permission.POST_NOTIFICATIONS)),
        Triple(Icons.Rounded.BatteryChargingFull, "Run in background", a.batteryExempt()),
    )
    val why = mapOf("Microphone" to "To hear distress sounds", "Location" to "For the map link and safe zones", "SMS" to "To send the SOS",
        "Notifications" to "For the \"Are you safe?\" alert", "Run in background" to "Keeps protection on with the screen off")
    rows.forEach { (icon, label, ok) ->
        InfoRow(icon, label, why[label] ?: "", tint = if (ok) Brand.Ok else Brand.Warn) {
            if (ok) StatusPill("Allowed", Brand.Ok) else TextButton({ if (label == "Run in background") a.askBattery() else a.requestPermissions() }) { Text("Allow") }
        }
    }
}

@Composable
private fun ChangePinDialog(set: Settings, onClose: () -> Unit) {
    var old by remember { mutableStateOf("") }
    var new by remember { mutableStateOf("") }
    var err by remember { mutableStateOf<String?>(null) }
    AlertDialog(onDismissRequest = onClose, icon = { Icon(Icons.Rounded.Lock, null) }, title = { Text("Change PIN") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                OutlinedTextField(old, { if (it.length <= 6 && it.all(Char::isDigit)) old = it }, label = { Text("Current PIN") }, singleLine = true,
                    visualTransformation = PasswordVisualTransformation(), keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.NumberPassword))
                OutlinedTextField(new, { if (it.length <= 6 && it.all(Char::isDigit)) new = it }, label = { Text("New PIN (4–6 digits)") }, singleLine = true,
                    visualTransformation = PasswordVisualTransformation(), keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.NumberPassword))
                err?.let { Text(it, color = Brand.Danger, fontSize = 13.sp) }
            }
        },
        confirmButton = {
            Button({ if (old != set.pin) err = "The current PIN is wrong." else { set.pin = new; onClose() } }, enabled = new.length >= 4) { Text("Save") }
        },
        dismissButton = { TextButton(onClose) { Text("Cancel") } })
}
