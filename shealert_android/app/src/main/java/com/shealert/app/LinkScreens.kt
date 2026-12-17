package com.shealert.app

import android.app.NotificationManager
import android.content.Intent
import android.net.Uri
import android.os.Build
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.Link
import androidx.compose.material.icons.rounded.NotificationsActive
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material.icons.rounded.NotificationsOff
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Under a contact's number: "App linked" (tap to unlink) or "Link app". */
@Composable
fun LinkChip(c: Contact, onLink: () -> Unit, onUnlink: () -> Unit) {
    if (c.linkedUid != null) StatusPill("App linked", Brand.Ok, Icons.Rounded.CheckCircle, Modifier.padding(top = 6.dp).clickable(onClick = onUnlink))
    else Row(Modifier.padding(top = 6.dp).clickable(onClick = onLink), verticalAlignment = Alignment.CenterVertically) {
        Icon(Icons.Rounded.Link, null, Modifier.size(16.dp), tint = MaterialTheme.colorScheme.primary)
        Spacer(Modifier.width(4.dp))
        Text("Link their SheAlert app", color = MaterialTheme.colorScheme.primary, fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
    }
}

/** Type the code shown in the contact's app. [onLinked] gets (their uid, the name their app is registered under), so the user can check it is the right person.
 */
@Composable
fun LinkAppDialog(contact: Contact, onDismiss: () -> Unit, onLinked: (String, String) -> Unit) {
    var text by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf<String?>(null) }
    val scope = rememberCoroutineScope()
    AlertDialog(
        onDismissRequest = onDismiss,
        icon = { Icon(Icons.Rounded.Link, null) },
        title = { Text("Link ${contact.name}'s app") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Muted("Ask ${contact.name} to open SheAlert → Contacts → Get alerts from someone → Show my code, then type it here. Your SOS will then also ring on their phone.")
                OutlinedTextField(text, { text = it.uppercase().take(8); error = null }, label = { Text("Code, like K7P-Q2M") }, singleLine = true,
                    isError = error != null, modifier = Modifier.fillMaxWidth(),
                    textStyle = MaterialTheme.typography.titleLarge.copy(fontFamily = FontFamily.Monospace, letterSpacing = 3.sp),
                    keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.Characters))
                error?.let { Text(it, color = Brand.Danger, fontSize = 13.sp) }
            }
        },
        confirmButton = {
            Button(enabled = !busy && normalizeCode(text) != null, onClick = {
                busy = true
                scope.launch {
                    val r = withContext(Dispatchers.IO) { Cloud.link(text) }
                    busy = false
                    r.onSuccess { onLinked(it.first, it.second) }.onFailure { error = it.message ?: "Could not link" }
                }
            }) { Text(if (busy) "Linking…" else "Link") }
        },
        dismissButton = { TextButton(onDismiss) { Text("Cancel") } },
    )
}

/** This phone's side: show a code so someone's SOS rings here; list who can alert this phone. */
@Composable
fun ReceiveAlertsCard(permTick: Int) {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    val senders by Store.alertSenders.collectAsStateWithLifecycle()
    var code by remember { mutableStateOf<Pair<String, Long>?>(null) }
    var busy by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf<String?>(null) }
    var now by remember { mutableLongStateOf(System.currentTimeMillis()) }
    var removing by remember { mutableStateOf<AlertSender?>(null) }
    LaunchedEffect(code) { while (code != null) { now = System.currentTimeMillis(); delay(1000) } }

    SectionCard(title = "Get alerts from someone", icon = Icons.Rounded.NotificationsActive) {
        Muted("Does a friend or family member use SheAlert? Show them your code. Once they add it, their SOS rings on this phone as a full-screen alarm with their location.")
        val c = code
        val left = c?.let { ((it.second - now) / 1000).coerceAtLeast(0) } ?: 0
        AnimatedContent(c != null && left > 0, transitionSpec = { (fadeIn() + scaleIn(initialScale = 0.92f)) togetherWith fadeOut() }, label = "code") { showing ->
            if (showing && c != null) Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Box(Modifier.background(MaterialTheme.colorScheme.primaryContainer, RoundedCornerShape(18.dp)).padding(horizontal = 26.dp, vertical = 14.dp)) {
                    Text(formatCode(c.first), fontSize = 34.sp, fontWeight = FontWeight.Bold, fontFamily = FontFamily.Monospace, letterSpacing = 4.sp,
                        color = MaterialTheme.colorScheme.onPrimaryContainer)
                }
                Muted("Valid for %d:%02d · works once".format(left / 60, left % 60), align = TextAlign.Center)
                OutlinedButton({
                    val send = Intent(Intent.ACTION_SEND).setType("text/plain")
                        .putExtra(Intent.EXTRA_TEXT, "My SheAlert code is ${formatCode(c.first)}. In SheAlert, go to Contacts, tap \"Link their SheAlert app\" under my name and type it (valid 15 minutes).")
                    runCatching { ctx.startActivity(Intent.createChooser(send, "Share code")) }
                }, shape = RoundedCornerShape(14.dp)) { Icon(Icons.Rounded.Share, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text("Share code") }
            } else Button(enabled = !busy, modifier = Modifier.fillMaxWidth().height(50.dp), shape = RoundedCornerShape(14.dp), onClick = {
                busy = true; error = null
                Cloud.registerInBackground(ctx)
                scope.launch {
                    val r = withContext(Dispatchers.IO) { Cloud.newCode() }
                    busy = false
                    r.onSuccess { code = it; now = System.currentTimeMillis() }.onFailure { error = it.message ?: "Could not get a code" }
                }
            }) { Text(when { busy -> "Getting a code…"; c != null -> "Get a new code"; else -> "Show my code" }) }
        }
        error?.let { Text(it, color = Brand.Danger, fontSize = 13.sp) }

        val nm = ctx.getSystemService(NotificationManager::class.java)
        val blocked = remember(permTick) {
            IncomingAlerts.ensureChannels(ctx)
            alertsBlocked(nm.areNotificationsEnabled(), nm.getNotificationChannel(IncomingAlerts.CH_SOS)?.importance)
        }
        if (blocked) Surface(shape = RoundedCornerShape(14.dp), color = Brand.Danger.copy(alpha = 0.10f), modifier = Modifier.fillMaxWidth()) {
            Row(Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Rounded.NotificationsOff, null, tint = Brand.Danger); Spacer(Modifier.width(10.dp))
                Text("Notifications are off, so an SOS cannot ring here.", fontSize = 13.sp, color = Brand.Danger, modifier = Modifier.weight(1f))
                TextButton({ runCatching { ctx.startActivity(Intent(android.provider.Settings.ACTION_APP_NOTIFICATION_SETTINGS)
                    .putExtra(android.provider.Settings.EXTRA_APP_PACKAGE, ctx.packageName)) } }) { Text("Turn on") }
            }
        }
        if (permTick >= 0 && Build.VERSION.SDK_INT >= 34 && !nm.canUseFullScreenIntent())
            TextButton({ runCatching { ctx.startActivity(Intent(android.provider.Settings.ACTION_MANAGE_APP_USE_FULL_SCREEN_INTENT, Uri.parse("package:${ctx.packageName}"))) } }) {
                Text("Allow full-screen alerts (needed to wake this phone)")
            }

        if (senders.isNotEmpty()) {
            Text("People whose SOS rings here", style = MaterialTheme.typography.titleSmall, modifier = Modifier.padding(top = 4.dp))
            senders.forEach { s ->
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Avatar(s.name.ifBlank { "?" }, 38.dp); Spacer(Modifier.width(12.dp))
                    Text(s.name.ifBlank { "Someone" }, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                    IconButton({ removing = s }) { Icon(Icons.Rounded.DeleteOutline, "Stop alerts from ${s.name}", tint = MaterialTheme.colorScheme.onSurfaceVariant) }
                }
            }
        }
    }
    removing?.let { s ->
        ConfirmDialog("Stop alerts from ${s.name.ifBlank { "this person" }}?", "Their SOS will no longer ring on this phone. They still have their other contacts and SMS.", "Stop alerts",
            onConfirm = {
                removing = null
                Store.setAlertSenders(Store.alertSenders.value - s)   // at once; the server copy follows when online
                Cloud.unlinkLater(ctx, s.uid)
            }, onDismiss = { removing = null })
    }
}
