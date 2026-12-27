package com.example.llumo.ui.theme

import android.app.Activity
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.dp
import androidx.core.view.WindowCompat

private val LocalLLuMoColors = staticCompositionLocalOf { LightColors }

/** Доступ к токенам вне Material: LLuMoTheme.colors.success */
object LLuMoTheme {
    val colors: LLuMoColors
        @Composable @ReadOnlyComposable get() = LocalLLuMoColors.current
}

object Dimens {
    val space1 = 4.dp
    val space2 = 8.dp
    val space3 = 12.dp
    val space4 = 16.dp
    val space5 = 20.dp
    val space6 = 24.dp
    val space8 = 32.dp
    val space10 = 40.dp
    val tap = 48.dp // минимальный размер нажимаемой области
}

private val LLuMoShapes = Shapes(
    extraSmall = RoundedCornerShape(14.dp),
    small = RoundedCornerShape(14.dp),      // --r-small
    medium = RoundedCornerShape(18.dp),     // --r-control
    large = RoundedCornerShape(28.dp),      // --r-poster
    extraLarge = RoundedCornerShape(28.dp),
)

private fun materialScheme(c: LLuMoColors, dark: Boolean) =
    (if (dark) darkColorScheme() else lightColorScheme()).copy(
        primary = c.accent,
        onPrimary = c.onAccent,
        primaryContainer = c.accentSoft,
        onPrimaryContainer = c.onAccentSoft,
        inversePrimary = if (dark) LightColors.accent else DarkColors.accent,
        secondary = c.inkSoft,
        onSecondary = c.paper,
        secondaryContainer = c.accentSoft,
        onSecondaryContainer = c.onAccentSoft,
        tertiary = c.person,
        onTertiary = c.paper,
        tertiaryContainer = c.personSurface,
        onTertiaryContainer = c.person,
        background = c.paper,
        onBackground = c.ink,
        surface = c.paper,
        onSurface = c.ink,
        surfaceVariant = c.layer,
        onSurfaceVariant = c.muted,
        surfaceTint = Color.Transparent,
        surfaceDim = c.paper2,
        surfaceBright = c.surface,
        surfaceContainerLowest = c.surface,
        surfaceContainerLow = c.sheet,
        surfaceContainer = c.card,
        surfaceContainerHigh = c.sheet,
        surfaceContainerHighest = c.layer,
        inverseSurface = c.ink,
        inverseOnSurface = c.paper,
        outline = c.strongLine,
        outlineVariant = c.line,
        error = c.error,
        onError = c.onError,
        errorContainer = c.errorSoft,
        onErrorContainer = c.error,
        scrim = Color(if (dark) 0xFF050A17 else 0xFF111A33),
    )

@Composable
fun LLuMoTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    glass: Boolean = false, // переключатель «матовое стекло» из настроек
    content: @Composable () -> Unit,
) {
    val colors = when {
        darkTheme && glass -> DarkGlassColors
        darkTheme -> DarkColors
        glass -> LightGlassColors
        else -> LightColors
    }
    // Material-компоненты всегда берут непрозрачные цвета: стекло включаем точечно
    val scheme = materialScheme(if (darkTheme) DarkColors else LightColors, darkTheme)

    val view = LocalView.current
    if (!view.isInEditMode) {
        SideEffect {
            val window = (view.context as Activity).window
            WindowCompat.getInsetsController(window, view).apply {
                isAppearanceLightStatusBars = !darkTheme
                isAppearanceLightNavigationBars = !darkTheme
            }
        }
    }

    CompositionLocalProvider(LocalLLuMoColors provides colors) {
        MaterialTheme(
            colorScheme = scheme,
            typography = Typography,
            shapes = LLuMoShapes,
            content = content,
        )
    }
}
