package com.shealert.app

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.InlineTextContent
import androidx.compose.foundation.text.appendInlineContent
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.Placeholder
import androidx.compose.ui.text.PlaceholderVerticalAlign
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp

const val TAGLINE = "Because every woman deserves to feel safe."

/** The full-colour logo (shield, profile, swoosh). Height is 1.12 × width. */
@Composable
fun SheAlertLogo(width: Dp, modifier: Modifier = Modifier) =
    Image(painterResource(R.drawable.ic_logo), "SheAlert", modifier.size(width, width * 1.12f))

/** The one-colour mark, for use on gradients and photos. */
@Composable
fun SheAlertMark(size: Dp, tint: Color = Color.White, modifier: Modifier = Modifier) =
    Icon(painterResource(R.drawable.ic_stat_shealert), null, modifier.size(size), tint = tint)

/**
 * The wordmark SHEΛLERT: "SHE" in indigo (light lavender on dark backgrounds), "ΛLERT" in the logo gradient.
 * The Λ is drawn (the font has no Greek letters), so it looks the same on every phone.
 */
@Composable
fun Wordmark(fontSize: TextUnit = 28.sp, modifier: Modifier = Modifier, onDark: Boolean = isSystemInDarkTheme()) {
    val she = if (onDark) Color(0xFFF1ECFF) else Brand.Indigo
    val lert = Brush.horizontalGradient(listOf(Brand.Gradient[1], Brand.Gradient[2]))
    val text = buildAnnotatedString {
        withStyle(SpanStyle(color = she)) { append("SHE") }
        appendInlineContent("lambda", "A")
        withStyle(SpanStyle(brush = lert)) { append("LERT") }
    }
    val lambda = InlineTextContent(Placeholder(0.76.em, 0.715.em, PlaceholderVerticalAlign.AboveBaseline)) {
        Canvas(Modifier.fillMaxSize()) {
            // Two legs of even thickness (inner edges parallel to the outer ones), as heavy as the font's ExtraBold stems.
            val w = size.width; val h = size.height; val t = w * 0.27f; val pad = w * 0.02f
            val notch = h * t / (w / 2f - pad)
            val p = Path().apply {
                moveTo(pad, h); lineTo(w / 2f, 0f); lineTo(w - pad, h); lineTo(w - pad - t, h); lineTo(w / 2f, notch); lineTo(pad + t, h); close()
            }
            drawPath(p, Brush.linearGradient(listOf(Brand.Gradient[0], Brand.Gradient[1]), Offset.Zero, Offset(w, h)))
        }
    }
    Text(text, modifier.semantics { contentDescription = "SheAlert" }, fontSize = fontSize, fontWeight = FontWeight.ExtraBold,
        fontFamily = Jakarta, letterSpacing = 0.06.em, inlineContent = mapOf("lambda" to lambda), maxLines = 1)
}

@Composable
fun Tagline(modifier: Modifier = Modifier, color: Color = MaterialTheme.colorScheme.onSurfaceVariant, fontSize: TextUnit = 15.sp, align: TextAlign = TextAlign.Center) =
    Text(TAGLINE, modifier, color = color, fontSize = fontSize, fontWeight = FontWeight.Medium, textAlign = align, lineHeight = fontSize * 1.35f,
        style = androidx.compose.ui.text.TextStyle(lineBreak = androidx.compose.ui.text.style.LineBreak.Heading))   // balanced lines

/** Logo and wordmark in one row, for screen headers. */
@Composable
fun BrandHeader(modifier: Modifier = Modifier, logo: Dp = 30.dp, fontSize: TextUnit = 22.sp) {
    Row(modifier, verticalAlignment = Alignment.CenterVertically) {
        SheAlertLogo(logo); Spacer(Modifier.width(10.dp)); Wordmark(fontSize)
    }
}

/**
 * The logo arriving: it springs up from small, fades in, and a soft brand-coloured glow breathes behind it.
 * Used on the welcome page and in Settings → About.
 */
@Composable
fun AnimatedLogo(width: Dp, modifier: Modifier = Modifier, glow: Boolean = true) {
    val scale = remember { Animatable(0.6f) }
    val alpha = remember { Animatable(0f) }
    LaunchedEffect(Unit) {
        alpha.animateTo(1f, tween(450))
    }
    LaunchedEffect(Unit) {
        scale.animateTo(1f, spring(dampingRatio = Spring.DampingRatioMediumBouncy, stiffness = Spring.StiffnessLow))
    }
    val pulse by rememberInfiniteTransition(label = "glow").animateFloat(0.85f, 1.08f,
        infiniteRepeatable(tween(2200, easing = LinearEasing), RepeatMode.Reverse), label = "glowScale")
    Box(modifier.size(width * 1.9f), contentAlignment = Alignment.Center) {
        if (glow) Box(Modifier.size(width * 1.8f).scale(pulse).alpha(alpha.value * 0.9f).clip(CircleShape).background(
            Brush.radialGradient(listOf(Brand.Gradient[1].copy(alpha = 0.32f), Brand.Gradient[0].copy(alpha = 0.10f), Color.Transparent))))
        SheAlertLogo(width, Modifier.graphicsLayer { scaleX = scale.value; scaleY = scale.value; this.alpha = alpha.value })
    }
}

/** The main call-to-action button: brand gradient, gently shrinks while pressed. */
@Composable
fun BrandButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true, icon: ImageVector? = null, trailingIcon: ImageVector? = null) {
    val source = remember { MutableInteractionSource() }
    val pressed by source.collectIsPressedAsState()
    val s by androidx.compose.animation.core.animateFloatAsState(if (pressed) 0.97f else 1f, spring(stiffness = Spring.StiffnessMedium), label = "press")
    Box(modifier.scale(s).clip(RoundedCornerShape(16.dp))
        .background(if (enabled) brandBrush() else Brush.linearGradient(listOf(MaterialTheme.colorScheme.outline, MaterialTheme.colorScheme.outline)))
        .clickable(source, androidx.compose.material3.ripple(color = Color.White), enabled = enabled, onClick = onClick)
        .padding(horizontal = 22.dp, vertical = 15.dp), contentAlignment = Alignment.Center) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            icon?.let { Icon(it, null, Modifier.size(19.dp), tint = Color.White); Spacer(Modifier.width(8.dp)) }
            Text(text, color = Color.White, fontWeight = FontWeight.Bold, fontSize = 16.sp)
            trailingIcon?.let { Spacer(Modifier.width(8.dp)); Icon(it, null, Modifier.size(18.dp), tint = Color.White) }
        }
    }
}
