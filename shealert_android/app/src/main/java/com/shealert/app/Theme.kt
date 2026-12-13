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

/** Brand colours. Semantic colours (danger, ok, warn) are the same in light and dark themes. */
object Brand {
    val Violet = Color(0xFF7C3AED)
    val VioletDeep = Color(0xFF5B21B6)
    val VioletSoft = Color(0xFFEDE9FE)
    val Rose = Color(0xFFE11D48)
    val RoseDeep = Color(0xFF9F1239)
    val Danger = Color(0xFFDC2626)
    val Ok = Color(0xFF059669)
    val Warn = Color(0xFFD97706)
    val Sky = Color(0xFF0284C7)
    val AvatarColors = listOf(Color(0xFF7C3AED), Color(0xFFDB2777), Color(0xFF0891B2), Color(0xFF059669), Color(0xFFD97706), Color(0xFF4F46E5))
}

private val Light = lightColorScheme(
    primary = Brand.Violet, onPrimary = Color.White, primaryContainer = Brand.VioletSoft, onPrimaryContainer = Brand.VioletDeep,
    secondary = Brand.Rose, onSecondary = Color.White, secondaryContainer = Color(0xFFFFE4E6), onSecondaryContainer = Brand.RoseDeep,
    error = Brand.Danger, background = Color(0xFFF7F6FB), onBackground = Color(0xFF1C1A27),
    surface = Color.White, onSurface = Color(0xFF1C1A27), surfaceVariant = Color(0xFFF1EFF7), onSurfaceVariant = Color(0xFF6B6880),
    outline = Color(0xFFD9D6E4), outlineVariant = Color(0xFFECEAF2),
)

private val Dark = darkColorScheme(
    primary = Color(0xFFA78BFA), onPrimary = Color(0xFF2E1065), primaryContainer = Color(0xFF3B2A63), onPrimaryContainer = Color(0xFFEDE9FE),
    secondary = Color(0xFFFB7185), onSecondary = Color(0xFF4C0519), secondaryContainer = Color(0xFF5B1528), onSecondaryContainer = Color(0xFFFFE4E6),
    error = Color(0xFFF87171), background = Color(0xFF110F18), onBackground = Color(0xFFEDEAF5),
    surface = Color(0xFF1B1824), onSurface = Color(0xFFEDEAF5), surfaceVariant = Color(0xFF262233), onSurfaceVariant = Color(0xFFA9A5BA),
    outline = Color(0xFF3A3548), outlineVariant = Color(0xFF2A2636),
)

private val Type = Typography().let { t ->
    t.copy(
        displaySmall = t.displaySmall.copy(fontWeight = FontWeight.Bold, letterSpacing = (-0.5).sp),
        headlineMedium = t.headlineMedium.copy(fontWeight = FontWeight.Bold, letterSpacing = (-0.3).sp),
        headlineSmall = t.headlineSmall.copy(fontWeight = FontWeight.Bold),
        titleLarge = t.titleLarge.copy(fontWeight = FontWeight.SemiBold),
        titleMedium = t.titleMedium.copy(fontWeight = FontWeight.SemiBold),
        labelLarge = t.labelLarge.copy(fontWeight = FontWeight.SemiBold, letterSpacing = 0.2.sp),
        bodyMedium = TextStyle(fontSize = 14.sp, lineHeight = 20.sp),
    )
}

private val AppShapes = Shapes(
    small = RoundedCornerShape(12.dp), medium = RoundedCornerShape(18.dp), large = RoundedCornerShape(24.dp), extraLarge = RoundedCornerShape(32.dp),
)

@Composable
fun SheAlertTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = if (isSystemInDarkTheme()) Dark else Light, typography = Type, shapes = AppShapes, content = content)
}
