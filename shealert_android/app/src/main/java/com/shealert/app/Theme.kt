package com.shealert.app

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.text.ExperimentalTextApi
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontVariation

/**
 * Brand colours, taken from the SheAlert logo (purple → magenta shield, indigo "SHE"). Red stays for emergencies only.
 * Semantic colours (danger, ok, warn) are the same in light and dark themes.
 */
object Brand {
    val Violet = Color(0xFF7C2AE8)
    val VioletDeep = Color(0xFF3B1585)
    val VioletSoft = Color(0xFFEFE6FF)
    val Magenta = Color(0xFFD6259B)
    val Indigo = Color(0xFF2A1E5C)
    val Rose = Color(0xFFE11D48)
    val RoseDeep = Color(0xFF9F1239)
    val Danger = Color(0xFFDC2626)
    val Ok = Color(0xFF059669)
    val Warn = Color(0xFFD97706)
    val Sky = Color(0xFF0284C7)
    /** The logo gradient: purple, orchid, magenta. */
    val Gradient = listOf(Color(0xFF6D28E8), Color(0xFFB026D6), Color(0xFFEC1E86))
    val AvatarColors = listOf(Color(0xFF7C2AE8), Color(0xFFD6259B), Color(0xFF0891B2), Color(0xFF059669), Color(0xFFD97706), Color(0xFF4F46E5))
}

/** Diagonal brand gradient (top-left purple to bottom-right magenta). */
fun brandBrush(colors: List<Color> = Brand.Gradient) = Brush.linearGradient(colors, start = Offset.Zero, end = Offset.Infinite)

private val Light = lightColorScheme(
    primary = Brand.Violet, onPrimary = Color.White, primaryContainer = Brand.VioletSoft, onPrimaryContainer = Brand.VioletDeep,
    secondary = Color(0xFFC0218F), onSecondary = Color.White, secondaryContainer = Color(0xFFFCE4F3), onSecondaryContainer = Color(0xFF6B0F4E),
    tertiary = Brand.Indigo, onTertiary = Color.White,
    error = Brand.Danger, background = Color(0xFFFBF8FF), onBackground = Color(0xFF1A1433),
    surface = Color.White, onSurface = Color(0xFF1A1433), surfaceVariant = Color(0xFFF2ECFB), onSurfaceVariant = Color(0xFF645C7A),
    outline = Color(0xFFDCD3EC), outlineVariant = Color(0xFFEDE7F6),
)

private val Dark = darkColorScheme(
    primary = Color(0xFFC9A7FF), onPrimary = Color(0xFF2E0B6E), primaryContainer = Color(0xFF43207F), onPrimaryContainer = Color(0xFFEFE6FF),
    secondary = Color(0xFFFF85CB), onSecondary = Color(0xFF5A0A40), secondaryContainer = Color(0xFF6E1653), onSecondaryContainer = Color(0xFFFFD8EE),
    tertiary = Color(0xFFE4DCFF), onTertiary = Brand.Indigo,
    error = Color(0xFFF87171), background = Color(0xFF0F0B1A), onBackground = Color(0xFFEEE8FA),
    surface = Color(0xFF19132A), onSurface = Color(0xFFEEE8FA), surfaceVariant = Color(0xFF241C38), onSurfaceVariant = Color(0xFFADA3C4),
    outline = Color(0xFF3B3152), outlineVariant = Color(0xFF2A2140),
)

/** Plus Jakarta Sans (SIL Open Font License, shealert_android/docs/brand/PlusJakartaSans-OFL.txt), one variable file. */
@OptIn(ExperimentalTextApi::class)
val Jakarta = FontFamily(listOf(400, 500, 600, 700, 800).map { w ->
    Font(R.font.plus_jakarta_sans, FontWeight(w), variationSettings = FontVariation.Settings(FontVariation.weight(w)))
})

private val Type = Typography().let { t ->
    fun TextStyle.j(w: FontWeight? = fontWeight, ls: TextUnit = letterSpacing) = copy(fontFamily = Jakarta, fontWeight = w, letterSpacing = ls)
    t.copy(
        displayLarge = t.displayLarge.j(FontWeight.ExtraBold), displayMedium = t.displayMedium.j(FontWeight.ExtraBold),
        displaySmall = t.displaySmall.j(FontWeight.ExtraBold, (-0.6).sp),
        headlineLarge = t.headlineLarge.j(FontWeight.ExtraBold, (-0.4).sp),
        headlineMedium = t.headlineMedium.j(FontWeight.ExtraBold, (-0.4).sp),
        headlineSmall = t.headlineSmall.j(FontWeight.Bold, (-0.2).sp),
        titleLarge = t.titleLarge.j(FontWeight.Bold), titleMedium = t.titleMedium.j(FontWeight.Bold), titleSmall = t.titleSmall.j(FontWeight.SemiBold),
        bodyLarge = t.bodyLarge.j(), bodyMedium = TextStyle(fontFamily = Jakarta, fontSize = 14.sp, lineHeight = 20.sp), bodySmall = t.bodySmall.j(),
        labelLarge = t.labelLarge.j(FontWeight.Bold, 0.2.sp), labelMedium = t.labelMedium.j(FontWeight.SemiBold), labelSmall = t.labelSmall.j(FontWeight.SemiBold),
    )
}

private val AppShapes = Shapes(
    small = RoundedCornerShape(12.dp), medium = RoundedCornerShape(18.dp), large = RoundedCornerShape(24.dp), extraLarge = RoundedCornerShape(32.dp),
)

@Composable
fun SheAlertTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = if (isSystemInDarkTheme()) Dark else Light, typography = Type, shapes = AppShapes, content = content)
}
