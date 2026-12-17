package com.shealert.app

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateDpAsState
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
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowForward
import androidx.compose.material.icons.rounded.Contacts
import androidx.compose.material.icons.rounded.DirectionsRun
import androidx.compose.material.icons.rounded.GppGood
import androidx.compose.material.icons.rounded.Hearing
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.NotificationsActive
import androidx.compose.material.icons.rounded.PersonAdd
import androidx.compose.material.icons.rounded.QuestionAnswer
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import kotlinx.coroutines.launch

/** First-run setup: four swipeable pages. */
@Composable
fun Onboarding(a: AppActions) {
    val pages = 4
    val pager = rememberPagerState { pages }
    val scope = rememberCoroutineScope()
    var name by remember { mutableStateOf(a.settings.userName) }
    var phone by remember { mutableStateOf(a.settings.userPhone) }
    var pin by remember { mutableStateOf("") }
    var addingContact by remember { mutableStateOf(false) }

    Column(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background).systemBarsPadding().imePadding()) {
        Row(Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            Text("SheAlert", style = MaterialTheme.typography.titleLarge, color = MaterialTheme.colorScheme.primary, modifier = Modifier.weight(1f))
            Muted("${pager.currentPage + 1} of $pages", size = 13)
        }
        HorizontalPager(pager, Modifier.weight(1f)) { page ->
            Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 24.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(16.dp)) {
                when (page) {
                    0 -> Welcome()
                    1 -> HowItWorks()
                    2 -> {
                        PageTitle("Allow access", "SheAlert needs these to protect you. Nothing leaves your phone except an SOS: an SMS, and an alert to contacts who linked their SheAlert app.")
                        SectionCard { PermissionList(a, a.permTick) }
                        Button({ a.requestPermissions() }, Modifier.fillMaxWidth().height(52.dp), shape = RoundedCornerShape(16.dp)) { Text("Allow all") }
                        if (a.permTick >= 0 && !a.batteryExempt()) TextButton({ a.askBattery() }, Modifier.fillMaxWidth()) { Text("Let it run in the background") }
                    }
                    else -> {
                        PageTitle("Almost done", "Your name and number go in the SOS, so your people know who needs help. Your PIN stops an alarm.")
                        OutlinedTextField(name, { name = it }, label = { Text("Your name") }, singleLine = true, modifier = Modifier.fillMaxWidth())
                        OutlinedTextField(phone, { if (it.length <= 16 && it.all { ch -> ch.isDigit() || ch == '+' || ch == ' ' }) phone = it }, label = { Text("Your phone number") },
                            singleLine = true, modifier = Modifier.fillMaxWidth(), keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Phone))
                        OutlinedTextField(pin, { if (it.length <= 6 && it.all(Char::isDigit)) pin = it }, label = { Text("Choose a PIN (4–6 digits)") },
                            singleLine = true, modifier = Modifier.fillMaxWidth(), visualTransformation = PasswordVisualTransformation(),
                            leadingIcon = { Icon(Icons.Rounded.Lock, null) }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.NumberPassword))
                        val contacts by Store.contacts.collectAsStateWithLifecycle()
                        SectionCard(title = "Emergency contacts", icon = Icons.Rounded.Contacts) {
                            if (contacts.isEmpty()) Muted("Add at least one person you trust. You can also do this later.")
                            contacts.forEach { c ->
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    Avatar(c.name, 36.dp); Spacer(Modifier.width(10.dp))
                                    Column { Text(c.name, fontWeight = FontWeight.Medium); Muted(c.number, size = 12) }
                                }
                            }
                            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                                OutlinedButton({ a.pickContact() }, Modifier.weight(1f), shape = RoundedCornerShape(14.dp)) { Text("From phone") }
                                OutlinedButton({ addingContact = true }, Modifier.weight(1f), shape = RoundedCornerShape(14.dp)) {
                                    Icon(Icons.Rounded.PersonAdd, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text("Type")
                                }
                            }
                        }
                        Muted("Test mode is on at first: an SOS is shown in the app and no SMS is sent. Turn it off in Settings when you're ready.", size = 12)
                    }
                }
            }
        }
        // dots + navigation
        Row(Modifier.fillMaxWidth().padding(20.dp), verticalAlignment = Alignment.CenterVertically) {
            Row(Modifier.weight(1f), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                repeat(pages) { i ->
                    val on = i == pager.currentPage
                    val w by animateDpAsState(if (on) 24.dp else 8.dp, label = "dotw")
                    val c by animateColorAsState(if (on) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outline, label = "dotc")
                    Box(Modifier.height(8.dp).width(w).clip(CircleShape).background(c))
                }
            }
            val last = pager.currentPage == pages - 1
            Button({
                if (!last) scope.launch { pager.animateScrollToPage(pager.currentPage + 1) }
                else { a.settings.userName = name.trim(); a.settings.userPhone = phone.trim(); a.settings.pin = pin; a.finishOnboarding() }
            }, enabled = !last || pin.length >= 4, shape = RoundedCornerShape(16.dp), modifier = Modifier.height(52.dp)) {
                Text(if (last) "Start using SheAlert" else "Next"); Spacer(Modifier.width(6.dp))
                Icon(Icons.AutoMirrored.Rounded.ArrowForward, null, Modifier.size(18.dp))
            }
        }
    }
    if (addingContact) AddContactDialog(onDismiss = { addingContact = false }) { n, num -> if (a.addContact(n, num)) addingContact = false }
}

@Composable
private fun PageTitle(title: String, body: String) {
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text(title, style = MaterialTheme.typography.headlineMedium)
        Muted(body, size = 15)
    }
}

@Composable
private fun Welcome() {
    Spacer(Modifier.height(12.dp))
    Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
        Box(Modifier.size(240.dp).clip(CircleShape).background(Brush.radialGradient(listOf(Color(0xFF8B5CF6), Brand.VioletDeep))), contentAlignment = Alignment.Center) {
            PulsingRings(Color.White, true, Modifier.fillMaxSize())
            Icon(Icons.Rounded.GppGood, null, tint = Color.White, modifier = Modifier.size(84.dp).scale(breathing(true, 0.05f)))
        }
    }
    Spacer(Modifier.height(8.dp))
    Text("Help that listens", style = MaterialTheme.typography.displaySmall, textAlign = TextAlign.Center, modifier = Modifier.fillMaxWidth())
    Muted("SheAlert listens for screams and feels for struggles. If you're in danger and can't reach your phone, it alerts the people you trust.",
        size = 16, align = TextAlign.Center, modifier = Modifier.fillMaxWidth())
}

@Composable
private fun HowItWorks() {
    PageTitle("How it works", "Four steps, all on your phone.")
    Step(Icons.Rounded.Hearing, "It hears distress", "Screams and shouts for help, in Urdu or English. It checks sound only when someone speaks, to save battery.")
    Step(Icons.Rounded.DirectionsRun, "It feels a struggle", "The motion sensors notice struggling or a fall.")
    Step(Icons.Rounded.QuestionAnswer, "It asks first", "If it's unsure, it asks \"Are you safe?\". Enter your PIN and nothing is sent.")
    Step(Icons.Rounded.NotificationsActive, "It alerts your people", "No answer, or a clear emergency: your contacts get an SMS with your location.")
}

@Composable
private fun Step(icon: androidx.compose.ui.graphics.vector.ImageVector, title: String, body: String) {
    Row(verticalAlignment = Alignment.Top) {
        IconBadge(icon, MaterialTheme.colorScheme.primary, 48.dp); Spacer(Modifier.width(14.dp))
        Column { Text(title, style = MaterialTheme.typography.titleMedium); Muted(body, size = 14) }
    }
}

