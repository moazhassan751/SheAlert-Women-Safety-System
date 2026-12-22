package com.shealert.app

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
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
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Call
import androidx.compose.material.icons.rounded.Campaign
import androidx.compose.material.icons.rounded.Place
import androidx.compose.material.icons.rounded.Sms
import androidx.compose.material.icons.rounded.VolumeUp
import androidx.compose.material3.Icon
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Text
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
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import android.os.SystemClock
import androidx.compose.foundation.BorderStroke
import kotlinx.coroutines.delay

/** Full-screen alerts drawn over the app: the "Are you safe?" check and the active SOS. */
@Composable
fun AlertLayer(s: LiveState, a: AppActions) {
    AnimatedVisibility(s.sosActive, enter = fadeIn() + scaleIn(initialScale = 0.94f), exit = fadeOut() + scaleOut(targetScale = 1.04f)) { SosActive(s, a) }
    AnimatedVisibility(!s.sosActive && s.pendingCheckUntil != null, enter = fadeIn() + scaleIn(initialScale = 0.94f), exit = fadeOut()) {
        // keep the last values while the exit animation runs
        var until by remember { mutableLongStateOf(0L) }
        var reason by remember { mutableStateOf("") }
        var totalMs by remember { mutableLongStateOf(0L) }
        s.pendingCheckUntil?.let { until = it; reason = s.checkReason ?: ""; totalMs = s.checkTotalMs ?: a.settings.countdownS * 1000L }
        SafetyCheck(until, totalMs, reason, a)
    }
}

@Composable
private fun Backdrop(colors: List<Color>, content: @Composable () -> Unit) {
    Box(Modifier.fillMaxSize().background(Brush.verticalGradient(colors))
        .clickable(interactionSource = remember { MutableInteractionSource() }, indication = null) {}) { content() }
}

@Composable
private fun SafetyCheck(until: Long, totalMs: Long, reason: String, a: AppActions) {
    val total = totalMs.coerceAtLeast(1L).toFloat()
    var now by remember { mutableLongStateOf(SystemClock.elapsedRealtime()) }
    LaunchedEffect(until) { while (true) { now = SystemClock.elapsedRealtime(); delay(100) } }
    val leftMs = (until - now).coerceAtLeast(0)
    var pin by remember { mutableStateOf("") }
    var err by remember { mutableIntStateOf(0) }
    val target = a.settings.pin
    fun digit(c: Char) {
        if (pin.length >= target.length) return
        pin += c
        if (pin.length == target.length) { if (pin == target) MonitorService.cancelCheck() else { err++; pin = "" } }
    }
    Backdrop(listOf(Color(0xFFB45309), Color(0xFFB91C1C))) {
        Column(Modifier.fillMaxSize().systemBarsPadding().verticalScroll(rememberScrollState()).padding(24.dp),
            horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(14.dp)) {
            Spacer(Modifier.height(8.dp))
            Text("Are you safe?", color = Color.White, fontSize = 32.sp, fontWeight = FontWeight.Bold)
            Text(friendlyReason(reason), color = Color.White.copy(alpha = 0.8f), fontSize = 13.sp, textAlign = TextAlign.Center)
            CountdownRing(leftMs / total, Color.White, Modifier.size(140.dp)) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Text("${(leftMs + 999) / 1000}", color = Color.White, fontSize = 52.sp, fontWeight = FontWeight.Bold)
                    Text("seconds", color = Color.White.copy(alpha = 0.8f), fontSize = 12.sp)
                }
            }
            Text("Enter your PIN to stop the alarm if you're OK. If not, an SOS is sent when the timer ends.", color = Color.White, fontSize = 14.sp, textAlign = TextAlign.Center)
            PinDots(pin.length, target.length, err)
            Box(Modifier.height(18.dp)) { if (err > 0) Text("Wrong PIN, try again", color = Color(0xFFFFF3C4), fontSize = 13.sp) }
            PinPad(::digit, { pin = pin.dropLast(1) })
            OutlinedButton({ a.sendPanic() }, Modifier.fillMaxWidth().height(52.dp), shape = RoundedCornerShape(16.dp),
                border = BorderStroke(1.5.dp, Color.White), colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)) {
                Text("I need help: send SOS now", fontWeight = FontWeight.Bold)
            }
        }
    }
}

@Composable
private fun SosActive(s: LiveState, a: AppActions) {
    var pin by remember { mutableStateOf("") }
    var err by remember { mutableIntStateOf(0) }
    val target = a.settings.pin
    val contacts = Store.contacts.value
    fun digit(c: Char) {
        if (pin.length >= target.length) return
        pin += c
        if (pin.length == target.length) { if (!a.stopSos(pin)) { err++ }; pin = "" }
    }
    Backdrop(listOf(Color(0xFFDC2626), Color(0xFF7F1D1D))) {
        Box(Modifier.fillMaxSize()) {
            PulsingRings(Color.White, true, Modifier.size(300.dp).align(Alignment.TopCenter).padding(top = 0.dp))
            Column(Modifier.fillMaxSize().systemBarsPadding().verticalScroll(rememberScrollState()).padding(horizontal = 24.dp, vertical = 16.dp),
                horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Box(Modifier.size(76.dp).scale(breathing(true, 0.08f, 600)).clip(CircleShape).background(Color.White.copy(alpha = 0.2f)), contentAlignment = Alignment.Center) {
                    Icon(Icons.Rounded.Campaign, null, tint = Color.White, modifier = Modifier.size(46.dp))
                }
                Text("SOS ACTIVE", color = Color.White, fontSize = 34.sp, fontWeight = FontWeight.Black, letterSpacing = 1.sp)
                Text(friendlyReason(s.sosReason ?: ""), color = Color.White.copy(alpha = 0.85f), fontSize = 13.sp, textAlign = TextAlign.Center)
                Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(20.dp)).background(Color.Black.copy(alpha = 0.18f)).padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    SosLine(Icons.Rounded.Sms, when {
                        a.settings.testMode -> "Test mode: the SOS is in the log, not sent"
                        contacts.isEmpty() -> "No contacts to alert"
                        else -> "SMS sent to " + contacts.joinToString { it.name }
                    })
                    SosLine(Icons.Rounded.Place, s.lastFix?.let { "Location $it" + if (a.settings.followUpMin > 0) " · updates every ${a.settings.followUpMin} min" else "" } ?: "Finding your location…")
                    if (a.settings.siren) SosLine(Icons.Rounded.VolumeUp, "Siren is sounding")
                }
                OutlinedButton({ a.call("15") }, Modifier.fillMaxWidth().height(50.dp), shape = RoundedCornerShape(16.dp),
                    border = BorderStroke(1.5.dp, Color.White), colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White)) {
                    Icon(Icons.Rounded.Call, null); Spacer(Modifier.width(8.dp)); Text("Call police (15)", fontWeight = FontWeight.Bold)
                }
                Text("Enter your PIN to stop the SOS", color = Color.White, fontSize = 14.sp)
                PinDots(pin.length, target.length, err)
                Box(Modifier.height(18.dp)) { if (err > 0) Text("Wrong PIN", color = Color(0xFFFFF3C4), fontSize = 13.sp) }
                PinPad(::digit, { pin = pin.dropLast(1) }, keySize = 60.dp)
            }
        }
    }
}

@Composable
private fun SosLine(icon: androidx.compose.ui.graphics.vector.ImageVector, text: String) =
    Row(verticalAlignment = Alignment.CenterVertically) {
        Icon(icon, null, tint = Color.White, modifier = Modifier.size(20.dp)); Spacer(Modifier.width(10.dp))
        Text(text, color = Color.White, fontSize = 13.sp)
    }

/** The detector's technical reason (kept as-is in the Activity log) in plain words for the alert screens. */
internal fun friendlyReason(raw: String): String {
    val r = raw.lowercase()
    val text = when {
        r.startsWith("sos button") -> "You held the SOS button"
        r.startsWith("no answer") -> "No answer to the safety check"
        // in Smart mode motion alone never sends an SOS: a motion-led fused alarm had a sound too
        r.startsWith("fused alarm") && r.contains("motion") -> "A distress sound and a struggle were detected"
        r.contains("audio") -> "A distress sound was detected"
        r.contains("motion") -> "A struggle or fall was detected"
        else -> raw
    }
    return if (r.contains("simulated")) "$text (demo)" else text
}
