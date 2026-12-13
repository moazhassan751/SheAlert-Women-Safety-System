package com.shealert.app

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Backspace
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.scale
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlin.math.abs
import kotlin.math.roundToInt

// ------------------------------------------------------------------ cards and labels

@Composable
fun SectionCard(
    modifier: Modifier = Modifier, title: String? = null, icon: ImageVector? = null,
    trailing: (@Composable () -> Unit)? = null, content: @Composable ColumnScope.() -> Unit,
) {
    Surface(modifier.fillMaxWidth(), shape = MaterialTheme.shapes.large, color = MaterialTheme.colorScheme.surface,
        border = androidx.compose.foundation.BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)) {
        Column(Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            if (title != null) Row(verticalAlignment = Alignment.CenterVertically) {
                if (icon != null) { IconBadge(icon, MaterialTheme.colorScheme.primary, 32.dp); Spacer(Modifier.width(10.dp)) }
                Text(title, style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
                trailing?.invoke()
            }
            content()
        }
    }
}

@Composable
fun IconBadge(icon: ImageVector, color: Color, size: Dp = 40.dp) {
    Box(Modifier.size(size).clip(RoundedCornerShape(size * 0.32f)).background(color.copy(alpha = 0.12f)), contentAlignment = Alignment.Center) {
        Icon(icon, null, tint = color, modifier = Modifier.size(size * 0.55f))
    }
}

@Composable
fun StatusPill(text: String, color: Color, icon: ImageVector? = null, modifier: Modifier = Modifier) {
    Row(modifier.clip(CircleShape).background(color.copy(alpha = 0.13f)).padding(horizontal = 10.dp, vertical = 5.dp),
        verticalAlignment = Alignment.CenterVertically) {
        if (icon != null) { Icon(icon, null, tint = color, modifier = Modifier.size(14.dp)); Spacer(Modifier.width(5.dp)) }
        else { Box(Modifier.size(7.dp).clip(CircleShape).background(color)); Spacer(Modifier.width(6.dp)) }
        Text(text, color = color, fontSize = 12.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
    }
}

@Composable
fun ScreenTitle(title: String, subtitle: String? = null) {
    Column(Modifier.padding(top = 4.dp, bottom = 2.dp)) {
        Text(title, style = MaterialTheme.typography.headlineMedium)
        subtitle?.let { Text(it, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant) }
    }
}

@Composable
fun Muted(text: String, modifier: Modifier = Modifier, size: Int = 13, align: TextAlign? = null) =
    Text(text, modifier, color = MaterialTheme.colorScheme.onSurfaceVariant, fontSize = size.sp, lineHeight = (size + 6).sp, textAlign = align)

@Composable
fun Avatar(name: String, size: Dp = 44.dp) {
    val c = Brand.AvatarColors[abs(name.hashCode()) % Brand.AvatarColors.size]
    val initials = name.split(" ").filter { it.isNotBlank() }.take(2).joinToString("") { it.first().uppercase() }.ifEmpty { "?" }
    Box(Modifier.size(size).clip(CircleShape).background(Brush.linearGradient(listOf(c, c.copy(alpha = 0.7f)))), contentAlignment = Alignment.Center) {
        Text(initials, color = Color.White, fontWeight = FontWeight.Bold, fontSize = (size.value * 0.36f).sp)
    }
}

@Composable
fun EmptyState(icon: ImageVector, title: String, body: String) {
    Column(Modifier.fillMaxWidth().padding(vertical = 18.dp), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Box(Modifier.size(64.dp).clip(CircleShape).background(MaterialTheme.colorScheme.primaryContainer), contentAlignment = Alignment.Center) {
            Icon(icon, null, tint = MaterialTheme.colorScheme.primary, modifier = Modifier.size(30.dp))
        }
        Text(title, style = MaterialTheme.typography.titleMedium)
        Muted(body, align = TextAlign.Center)
    }
}

// ------------------------------------------------------------------ inputs

/** A segmented control with an animated selection. */
@Composable
fun <T> Segmented(options: List<Pair<T, String>>, selected: T, enabled: Boolean = true, onSelect: (T) -> Unit) {
    Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(14.dp)).background(MaterialTheme.colorScheme.surfaceVariant).padding(4.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        options.forEach { (v, label) ->
            val on = v == selected
            val bg by animateColorAsState(if (on) MaterialTheme.colorScheme.surface else Color.Transparent, tween(220), label = "seg")
            val fg by animateColorAsState(if (on) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant, tween(220), label = "segfg")
            Box(Modifier.weight(1f).clip(RoundedCornerShape(11.dp)).background(bg)
                .clickable(enabled = enabled) { onSelect(v) }.padding(vertical = 10.dp), contentAlignment = Alignment.Center) {
                Text(label, color = if (enabled) fg else fg.copy(alpha = 0.5f), fontWeight = if (on) FontWeight.Bold else FontWeight.Medium, fontSize = 13.sp, maxLines = 1)
            }
        }
    }
}

@Composable
fun SwitchRow(icon: ImageVector, title: String, subtitle: String, checked: Boolean, enabled: Boolean = true, onChange: (Boolean) -> Unit) {
    Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(14.dp)).clickable(enabled = enabled) { onChange(!checked) }.padding(vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically) {
        IconBadge(icon, MaterialTheme.colorScheme.primary, 38.dp); Spacer(Modifier.width(12.dp))
        Column(Modifier.weight(1f)) { Text(title, fontWeight = FontWeight.Medium); Muted(subtitle, size = 12) }
        Spacer(Modifier.width(8.dp))
        Switch(checked, onChange, enabled = enabled, colors = SwitchDefaults.colors(checkedTrackColor = MaterialTheme.colorScheme.primary))
    }
}

@Composable
fun InfoRow(icon: ImageVector, title: String, subtitle: String, tint: Color = MaterialTheme.colorScheme.primary, trailing: (@Composable RowScope.() -> Unit)? = null) {
    Row(Modifier.fillMaxWidth().padding(vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        IconBadge(icon, tint, 38.dp); Spacer(Modifier.width(12.dp))
        Column(Modifier.weight(1f)) { Text(title, fontWeight = FontWeight.Medium); Muted(subtitle, size = 12) }
        trailing?.invoke(this)
    }
}

// ------------------------------------------------------------------ PIN

/** PIN dots; shakes when [errorKey] changes. */
@Composable
fun PinDots(length: Int, max: Int, errorKey: Int, color: Color = Color.White) {
    val shake = remember { Animatable(0f) }
    LaunchedEffect(errorKey) {
        if (errorKey > 0) for (x in listOf(18f, -16f, 12f, -8f, 4f, 0f)) shake.animateTo(x, tween(45))
    }
    Row(Modifier.offset { IntOffset(shake.value.roundToInt(), 0) }, horizontalArrangement = Arrangement.spacedBy(14.dp)) {
        repeat(max) { i ->
            val filled = i < length
            val s by animateFloatAsState(if (filled) 1f else 0.7f, spring(dampingRatio = 0.4f), label = "dot")
            Box(Modifier.size(16.dp).scale(s).clip(CircleShape)
                .background(if (filled) color else Color.Transparent).border(2.dp, color.copy(alpha = 0.8f), CircleShape))
        }
    }
}

/** A numeric keypad, so no system keyboard covers the screen during an alert. */
@Composable
fun PinPad(onDigit: (Char) -> Unit, onDelete: () -> Unit, color: Color = Color.White, keySize: Dp = 70.dp) {
    val haptic = LocalHapticFeedback.current
    Column(verticalArrangement = Arrangement.spacedBy(10.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        listOf("123", "456", "789", " 0<").forEach { row ->
            Row(horizontalArrangement = Arrangement.spacedBy(18.dp)) {
                row.forEach { k ->
                    val mod = Modifier.size(keySize).clip(CircleShape)
                    when (k) {
                        ' ' -> Spacer(mod)
                        '<' -> Box(mod.clickable { haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove); onDelete() }, contentAlignment = Alignment.Center) {
                            Icon(Icons.AutoMirrored.Rounded.Backspace, "Delete", tint = color)
                        }
                        else -> Box(mod.background(color.copy(alpha = 0.14f)).clickable { haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove); onDigit(k) },
                            contentAlignment = Alignment.Center) { Text("$k", color = color, fontSize = 28.sp, fontWeight = FontWeight.Medium) }
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------------ animated pieces

/** Rings that expand and fade behind the shield while protection is on. */
@Composable
fun PulsingRings(color: Color, active: Boolean, modifier: Modifier = Modifier) {
    val t = rememberInfiniteTransition(label = "rings")
    val phase by t.animateFloat(0f, 1f, infiniteRepeatable(tween(2400, easing = LinearEasing), RepeatMode.Restart), label = "phase")
    Canvas(modifier) {
        if (!active) return@Canvas
        val r0 = size.minDimension / 2f * 0.58f
        repeat(3) { i ->
            val p = (phase + i / 3f) % 1f
            drawCircle(color.copy(alpha = (1f - p) * 0.35f), radius = r0 + (size.minDimension / 2f - r0) * p, style = Stroke(width = 3.dp.toPx()))
        }
    }
}

/** A gentle breathing scale for a live element. */
@Composable
fun breathing(active: Boolean, amount: Float = 0.04f, ms: Int = 1400): Float {
    val t = rememberInfiniteTransition(label = "breath")
    val v by t.animateFloat(1f - amount, 1f + amount, infiniteRepeatable(tween(ms, easing = FastOutSlowInEasing), RepeatMode.Reverse), label = "b")
    return if (active) v else 1f
}

/** Countdown ring; [fraction] = time left / total. */
@Composable
fun CountdownRing(fraction: Float, color: Color, modifier: Modifier = Modifier, content: @Composable BoxScope.() -> Unit) {
    val f by animateFloatAsState(fraction.coerceIn(0f, 1f), tween(250, easing = LinearEasing), label = "ring")
    Box(modifier.aspectRatio(1f), contentAlignment = Alignment.Center) {
        Canvas(Modifier.fillMaxSize()) {
            val w = 10.dp.toPx()
            drawArc(color.copy(alpha = 0.2f), 0f, 360f, false, style = Stroke(w), topLeft = Offset(w / 2, w / 2), size = androidx.compose.ui.geometry.Size(size.width - w, size.height - w))
            drawArc(color, -90f, 360f * f, false, style = Stroke(w, cap = StrokeCap.Round), topLeft = Offset(w / 2, w / 2),
                size = androidx.compose.ui.geometry.Size(size.width - w, size.height - w))
        }
        content()
    }
}

/** Small line chart of recent scores, with the alarm threshold as a dashed level. */
@Composable
fun Sparkline(values: List<Float>, color: Color, modifier: Modifier = Modifier, threshold: Float? = null) {
    val grid = MaterialTheme.colorScheme.outlineVariant
    Canvas(modifier) {
        if (threshold != null) {
            val y = size.height * (1f - threshold)
            drawLine(grid, Offset(0f, y), Offset(size.width, y), strokeWidth = 1.5.dp.toPx(),
                pathEffect = androidx.compose.ui.graphics.PathEffect.dashPathEffect(floatArrayOf(8f, 8f)))
        }
        if (values.size < 2) return@Canvas
        val step = size.width / (SPARK_POINTS - 1)
        val x0 = size.width - step * (values.size - 1)
        val line = Path(); val fill = Path()
        values.forEachIndexed { i, v ->
            val x = x0 + step * i; val y = size.height * (1f - v.coerceIn(0f, 1f))
            if (i == 0) { line.moveTo(x, y); fill.moveTo(x, size.height); fill.lineTo(x, y) } else { line.lineTo(x, y); fill.lineTo(x, y) }
        }
        fill.lineTo(size.width, size.height); fill.close()
        drawPath(fill, Brush.verticalGradient(listOf(color.copy(alpha = 0.28f), Color.Transparent)))
        drawPath(line, color, style = Stroke(2.dp.toPx(), cap = StrokeCap.Round))
    }
}

const val SPARK_POINTS = 40

/**
 * Press and hold to confirm (prevents an SOS from a pocket tap). The fill grows while held;
 * releasing early cancels.
 */
@Composable
fun HoldButton(
    modifier: Modifier = Modifier, holdMs: Int = 1500, colors: List<Color>, onDone: () -> Unit,
    content: @Composable BoxScope.(progress: Float) -> Unit,
) {
    val progress = remember { Animatable(0f) }
    val scope = rememberCoroutineScope()
    val haptic = LocalHapticFeedback.current
    val done by rememberUpdatedState(onDone)
    val pressScale by animateFloatAsState(if (progress.value > 0f) 0.97f else 1f, label = "press")
    Box(modifier.graphicsLayer { scaleX = pressScale; scaleY = pressScale }.clip(RoundedCornerShape(24.dp))
        .background(Brush.horizontalGradient(colors))
        .pointerInput(Unit) {
            detectTapGestures(onPress = {
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                var job: Job? = null
                job = scope.launch {
                    // Measured on the real clock: an animation would finish at once on phones
                    // with "Remove animations" on, and a plain tap would then send an SOS.
                    val start = System.nanoTime()
                    while (true) {
                        val p = (System.nanoTime() - start) / (holdMs * 1_000_000f)
                        if (p >= 1f) break
                        progress.snapTo(p)
                        kotlinx.coroutines.delay(16)
                    }
                    progress.snapTo(1f)
                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                    done()
                    progress.snapTo(0f)
                }
                tryAwaitRelease()
                if (progress.value < 1f) { job.cancel(); scope.launch { progress.animateTo(0f, tween(250)) } }
            })
        }) {
        Box(Modifier.matchParentSize().drawFill(progress.value))
        content(progress.value)
    }
}

private fun Modifier.drawFill(p: Float) = this.drawBehind {
    drawRect(Color.White.copy(alpha = 0.22f), size = androidx.compose.ui.geometry.Size(size.width * p, size.height))
}

/** Bottom-of-screen spacer so content clears the navigation bar. */
@Composable
fun BottomGap() = Spacer(Modifier.height(24.dp))
