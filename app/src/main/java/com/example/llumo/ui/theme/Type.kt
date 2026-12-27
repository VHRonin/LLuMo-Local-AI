package com.example.llumo.ui.theme

import androidx.compose.material3.Typography
import androidx.compose.ui.text.ExperimentalTextApi
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontVariation
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import com.example.llumo.R

@OptIn(ExperimentalTextApi::class)
private fun inter(weight: Int) = Font(
    resId = R.font.inter,
    weight = FontWeight(weight),
    variationSettings = FontVariation.Settings(FontVariation.weight(weight)),
)

val Inter = FontFamily(inter(400), inter(500), inter(550), inter(600), inter(650), inter(700))

private fun style(size: Int, line: Int, weight: Int = 400, spacing: Double = -0.003) = TextStyle(
    fontFamily = Inter,
    fontSize = size.sp,
    lineHeight = line.sp,
    fontWeight = FontWeight(weight),
    letterSpacing = spacing.em,
)

val Typography = Typography(
    displayLarge = style(57, 64, 700, -0.028),
    displayMedium = style(45, 52, 700, -0.028),
    displaySmall = style(34, 39, 700, -0.028),   // h1
    headlineLarge = style(32, 37, 700, -0.028),  // заголовок интро
    headlineMedium = style(26, 30, 650, -0.028), // пустые состояния
    headlineSmall = style(20, 24, 650, -0.022),  // шторки и диалоги
    titleLarge = style(22, 26, 650, -0.028),     // h2, TopAppBar
    titleMedium = style(16, 21, 650),            // название строки, h3
    titleSmall = style(15, 19, 650),
    bodyLarge = style(16, 24),                   // сообщения, поля ввода
    bodyMedium = style(14, 20),
    bodySmall = style(13, 18),                   // подписи, подсказки
    labelLarge = style(15, 19, 650),             // кнопки
    labelMedium = style(13, 17, 650),            // заголовки секций
    labelSmall = style(12, 15, 500),             // мелкие метки
)
