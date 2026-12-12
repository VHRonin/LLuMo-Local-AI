package com.example.native_llama

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class StreamingTextTest {
    @Test
    fun retainsSplitUnicodeAndMatchesStopAcrossPieces() {
        val output = StreamingText(listOf("🛑стоп", "END"))
        val bytes = "Привет 🙂🛑стопскрыто".encodeToByteArray()
        for (byte in bytes) output.append(byteArrayOf(byte))
        assertEquals("Привет 🙂", output.snapshot())
        assertTrue(output.stopped)
    }

    @Test
    fun releasesFalsePrefixesAndFinishesWithIncompleteStop() {
        val output = StreamingText(listOf("###", "#####"))
        output.append("Ответ ##".encodeToByteArray())
        assertEquals("Ответ ", output.snapshot())
        output.append("x ##".encodeToByteArray())
        assertEquals("Ответ ##x ", output.snapshot())
        output.finish()
        assertEquals("Ответ ##x ##", output.snapshot())
        assertFalse(output.stopped)
    }

    @Test
    fun incompleteCharacterIsInvisibleUntilFinish() {
        val output = StreamingText(emptyList())
        output.append("A".encodeToByteArray())
        output.append(byteArrayOf(0xF0.toByte(), 0x9F.toByte()))
        assertEquals("A", output.snapshot())
        output.finish()
        assertEquals("A�", output.snapshot())
    }
}
