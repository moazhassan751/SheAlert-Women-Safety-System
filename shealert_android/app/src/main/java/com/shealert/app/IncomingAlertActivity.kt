package com.shealert.app

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.tween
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
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Call
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.LocalPolice
import androidx.compose.material.icons.rounded.Map
import androidx.compose.material.icons.rounded.VolumeOff
import androidx.compose.material.icons.rounded.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle

/** Full-screen alert on the contact's phone (shown over the lock screen). */
class IncomingAlertActivity : ComponentActivity() {
    /** The person whose notification was tapped; without one, the most urgent alert is shown. */
    private var shownUid by mutableStateOf<String?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        shownUid = intent.getStringExtra(IncomingAlerts.EXTRA_UID)
        IncomingAlerts.restore(this)
        setContent {
            SheAlertTheme {
                val all by IncomingAlerts.all.collectAsStateWithLifecycle()
                val st = shownUid?.let { all[it] } ?: currentIncoming(all)
                if (st == null) { LaunchedEffect(Unit) { finish() }; return@SheAlertTheme }
                val uid = st.alert.senderUid
                IncomingAlertScreen(st,
                    openMap = { url -> runCatching { startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url))) } },
                    dial = { n -> runCatching { startActivity(Intent(Intent.ACTION_DIAL, Uri.parse("tel:$n"))) } },
                    stopSound = { IncomingAlerts.stopSound(this, uid) },
                    close = { IncomingAlerts.stopSound(this, uid); finish() })
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        intent.getStringExtra(IncomingAlerts.EXTRA_UID)?.let { shownUid = it }
    }
}

@Composable
fun IncomingAlertScreen(s: IncomingState, openMap: (String) -> Unit, dial: (String) -> Unit, stopSound: () -> Unit, close: () -> Unit) {
    val a = s.alert
    val name = a.senderName.ifBlank { "Someone" }
    val top by animateColorAsState(if (s.safe) Brand.Ok else Brand.Danger, tween(600), label = "top")
    val bottom by animateColorAsState(if (s.safe) Color(0xFF065F46) else Brand.RoseDeep, tween(600), label = "bottom")
    Box(Modifier.fillMaxSize().background(Brush.verticalGradient(listOf(top, bottom))).systemBarsPadding()) {
        Column(Modifier.fillMaxSize().padding(24.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            if (a.test) Text("TEST ALERT · nobody is in danger", color = Color.White, fontWeight = FontWeight.Bold,
                modifier = Modifier.background(Color.Black.copy(alpha = 0.25f), RoundedCornerShape(50)).padding(horizontal = 14.dp, vertical = 6.dp))
            Spacer(Modifier.weight(0.6f))
            Box(Modifier.size(170.dp), contentAlignment = Alignment.Center) {
                PulsingRings(Color.White, active = !s.safe, modifier = Modifier.fillMaxSize())
                Icon(if (s.safe) Icons.Rounded.CheckCircle else Icons.Rounded.Warning, null, tint = Color.White, modifier = Modifier.size(64.dp))
            }
            Spacer(Modifier.height(24.dp))
            Text(if (s.safe) "$name is safe now" else "$name may be in danger", color = Color.White, fontSize = 30.sp,
                fontWeight = FontWeight.Bold, textAlign = TextAlign.Center, lineHeight = 36.sp)
            Spacer(Modifier.height(10.dp))
            Text(if (s.safe) "The SOS was stopped with her PIN at ${a.time}" else "${a.reason.replaceFirstChar { it.uppercase() }} · ${a.time}",
                color = Color.White.copy(alpha = 0.9f), fontSize = 17.sp, textAlign = TextAlign.Center)
            a.accM?.takeIf { !s.safe }?.let { Text("Location accurate to about ${it.toInt()} m", color = Color.White.copy(alpha = 0.75f), fontSize = 14.sp, modifier = Modifier.padding(top = 6.dp)) }
            Spacer(Modifier.weight(1f))
            Column(verticalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.fillMaxWidth()) {
                if (!s.safe) {
                    a.mapUrl()?.let { url -> BigButton(Icons.Rounded.Map, "Open map", primary = true) { openMap(url) } }
                    if (a.senderPhone.isNotBlank()) BigButton(Icons.Rounded.Call, "Call $name") { dial(a.senderPhone) }
                    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        BigButton(Icons.Rounded.LocalPolice, "Call 15", Modifier.weight(1f)) { dial("15") }
                        if (!s.soundStopped) BigButton(Icons.Rounded.VolumeOff, "Stop sound", Modifier.weight(1f)) { stopSound() }
                    }
                } else BigButton(Icons.Rounded.CheckCircle, "Close", primary = true) { close() }
            }
        }
    }
}

@Composable
private fun BigButton(icon: ImageVector, text: String, modifier: Modifier = Modifier.fillMaxWidth(), primary: Boolean = false, onClick: () -> Unit) {
    val shape = RoundedCornerShape(18.dp)
    if (primary) Button(onClick, modifier.height(58.dp), shape = shape,
        colors = ButtonDefaults.buttonColors(containerColor = Color.White, contentColor = Brand.RoseDeep)) {
        Icon(icon, null); Spacer(Modifier.width(8.dp)); Text(text, fontWeight = FontWeight.SemiBold, fontSize = 17.sp)
    } else OutlinedButton(onClick, modifier.height(58.dp), shape = shape,
        colors = ButtonDefaults.outlinedButtonColors(contentColor = Color.White),
        border = androidx.compose.foundation.BorderStroke(1.5.dp, Color.White.copy(alpha = 0.7f))) {
        Icon(icon, null); Spacer(Modifier.width(8.dp)); Text(text, fontWeight = FontWeight.SemiBold, fontSize = 16.sp)
    }
}
