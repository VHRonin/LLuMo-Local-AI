package com.example.native_llama

import java.nio.ByteBuffer
import java.nio.CharBuffer
import java.nio.charset.CodingErrorAction

/** Retains incomplete UTF-8 and possible stop prefixes until they can be classified. */
internal class StreamingText(private val stops: List<String>) {
    private val decoder = Charsets.UTF_8.newDecoder()
        .onMalformedInput(CodingErrorAction.REPLACE)
        .onUnmappableCharacter(CodingErrorAction.REPLACE)
    private val text = StringBuilder()
    private var bytes = ByteArray(0)
    private var prefix = ""
    var stopped: Boolean = false
        private set
    val length: Int get() = text.length

    fun append(piece: ByteArray) {
        if (!stopped) accept(decode(piece, end = false))
    }

    fun finish() {
        if (stopped) return
        accept(decode(ByteArray(0), end = true))
        if (!stopped) {
            text.append(prefix)
            prefix = ""
        }
    }

    fun snapshot(): String = text.toString()

    private fun decode(piece: ByteArray, end: Boolean): String {
        val input = ByteBuffer.wrap(if (bytes.isEmpty()) piece else bytes + piece)
        val output = CharBuffer.allocate(input.remaining())
        val status = decoder.decode(input, output, end)
        if (status.isError) status.throwException()
        if (end) decoder.flush(output)
        bytes = ByteArray(input.remaining())
        input.get(bytes)
        return output.flip().toString()
    }

    private fun accept(decoded: String) {
        val pending = prefix + decoded
        var firstMatch = pending.length
        var keep = 0
        for (stop in stops) {
            val index = pending.indexOf(stop)
            if (index >= 0) firstMatch = minOf(firstMatch, index)
            for (size in minOf(pending.length, stop.length - 1) downTo keep + 1) {
                if (pending.regionMatches(pending.length - size, stop, 0, size)) {
                    keep = size
                    break
                }
            }
        }
        stopped = firstMatch < pending.length
        if (stopped) {
            text.append(pending, 0, firstMatch)
            prefix = ""
        } else {
            val visibleEnd = pending.length - keep
            text.append(pending, 0, visibleEnd)
            prefix = pending.substring(visibleEnd)
        }
    }
}
