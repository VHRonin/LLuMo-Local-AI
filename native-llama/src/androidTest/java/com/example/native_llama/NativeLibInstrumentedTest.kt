package com.example.native_llama

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class NativeLibInstrumentedTest {
    private val cacheDir = InstrumentationRegistry.getInstrumentation().targetContext.cacheDir

    @Test
    fun decodesMultipleBatchesAndKeepsUserMarkersLiteral() = runBlocking {
        val fixture = File.createTempFile("llumo", ".gguf", cacheDir)
        val bridge = NativeLib()
        try {
            fixture.writeBytes(testDecoderGguf())
            val loadOptions = ModelLoadOptions(nCtx = 512, nThreads = 1, nBatch = 16, nUbatch = 8)
            val spec = ModelSpec("test", fixture.absolutePath, loadOptions)
            val options = GenerationOptions(nPredict = 4, temperature = 0f)
            suspend fun generate(prompt: String, settings: GenerationOptions): GenerationState.Finished {
                val run = bridge.generate(spec, GenerationRequest(prompt, options = settings))
                return withTimeout(30_000) {
                    run.state.first { it is GenerationState.Finished } as GenerationState.Finished
                }
            }

            val first = generate("<|marker|>".repeat(20), options)
            assertEquals(first.error?.message, FinishReason.TOKEN_LIMIT, first.reason)
            // Each 10-byte marker in the message takes two test tokens. The template adds one control token.
            assertEquals(41, first.metrics.promptTokens)
            assertEquals(4, first.metrics.generatedTokens)
            assertEquals("0000", first.text)

            val tooLong = generate("hello".repeat(511), options)
            assertEquals(NativeError.PROMPT_TOO_LONG, tooLong.error?.code)
            val limited = generate("hello".repeat(509), options.copy(nPredict = -1))
            assertEquals(FinishReason.CONTEXT_LIMIT, limited.reason)
            assertEquals("00", limited.text)

            val second = generate("hello", options.copy(stop = listOf("00")))
            assertEquals(FinishReason.STOP_SEQUENCE, second.reason)
            assertEquals(2, second.metrics.promptTokens)
            assertEquals("", second.text)
            bridge.unloadModel(spec.id)

            val handle = bridge.loadModel(spec.path)
            assertTrue(bridge.startChat(handle, "", 512))
            val text = StringBuilder()
            bridge.generateStreaming(handle, "hello", 3, object : TokenCallback {
                override fun onToken(token: String) {
                    text.append(token)
                }
            })
            assertEquals("000", text.toString())
            bridge.resetChat(handle)
            bridge.freeModel(handle)
        } finally {
            bridge.close()
            bridge.awaitClosed()
            fixture.delete()
        }
    }

    @Test
    fun inspectsGgufWithoutLoadingWeights() = runBlocking {
        val fixture = File.createTempFile("llumo", ".gguf", cacheDir)
        val bridge = NativeLib()
        try {
            fixture.writeBytes(tinyGguf())
            val info = bridge.inspectModel(fixture.absolutePath)
            assertEquals("Проверка 🙂", info.name)
            assertEquals("llama", info.architecture)
            assertEquals(fixture.length(), info.fileSizeBytes)
            assertTrue(info.quantization.orEmpty().contains("F32"))
            assertTrue(bridge.models.value.isEmpty())
        } finally {
            bridge.close()
            bridge.awaitClosed()
            fixture.delete()
        }
    }

    @Test
    fun reportsInvalidAndTruncatedFilesAndLegacyFailures() = runBlocking {
        val fixture = File.createTempFile("llumo", ".gguf", cacheDir)
        val missing = File(fixture.parentFile, "${fixture.name}.missing")
        val bridge = NativeLib()
        try {
            assertEquals(NativeError.FILE_UNREADABLE, failure { bridge.inspectModel(missing.absolutePath) }.code)
            fixture.writeText("not a GGUF")
            assertEquals(NativeError.INVALID_GGUF, failure { bridge.inspectModel(fixture.absolutePath) }.code)
            fixture.writeBytes(tinyGguf(truncated = true))
            assertEquals(NativeError.INVALID_GGUF, failure { bridge.inspectModel(fixture.absolutePath) }.code)
            fixture.writeBytes(tinyGguf(splitCount = 2))
            assertEquals(NativeError.UNSUPPORTED_MODEL, failure { bridge.inspectModel(fixture.absolutePath) }.code)
            assertEquals(0L, bridge.loadModel(missing.absolutePath))
            assertFalse(bridge.startChat(0L, "Hello", 512))
            bridge.resetChat(0L)
            bridge.freeModel(0L)
            bridge.freeModel(0L)
        } finally {
            bridge.close()
            bridge.awaitClosed()
            fixture.delete()
        }
    }

    @Test
    fun loadFailureReachesModelAndGenerationStates() = runBlocking {
        val fixture = File.createTempFile("llumo", ".gguf", cacheDir)
        val bridge = NativeLib()
        try {
            fixture.writeBytes(tinyGguf(architecture = "llumo_unknown"))
            val spec = ModelSpec("test", fixture.absolutePath)
            val loading = async { failure { bridge.loadModel(spec) } }
            val run = bridge.generate(spec, GenerationRequest("Hello"))
            assertEquals(NativeError.UNSUPPORTED_MODEL, loading.await().code)
            val terminal = run.state.first { it is GenerationState.Finished } as GenerationState.Finished
            assertEquals(FinishReason.FAILED, terminal.reason)
            assertEquals(NativeError.UNSUPPORTED_MODEL, terminal.error?.code)
            assertEquals(NativeError.UNSUPPORTED_MODEL, (bridge.models.value[spec.id] as ModelState.Failed).error.code)
            bridge.unloadModel(spec.id)
            assertTrue(bridge.models.value.isEmpty())
        } finally {
            bridge.close()
            bridge.awaitClosed()
            fixture.delete()
        }
    }

    private suspend fun failure(block: suspend () -> Unit): NativeLlamaException {
        try {
            block()
        } catch (error: NativeLlamaException) {
            return error
        }
        error("Expected a typed bridge failure")
    }

    // One layer, F32 weights and llama.cpp's test tokenizer (five bytes per ordinary token).
    private fun testDecoderGguf(): ByteArray {
        val header = ByteBuffer.allocate(4096).order(ByteOrder.LITTLE_ENDIAN)
        fun text(value: String) {
            val bytes = value.encodeToByteArray()
            header.putLong(bytes.size.toLong()).put(bytes)
        }
        fun key(name: String, type: Int) {
            text(name)
            header.putInt(type)
        }
        val width = 32
        val tensors = listOf(
            "token_embd", "output_norm", "output", "blk.0.attn_norm",
            "blk.0.attn_q", "blk.0.attn_k", "blk.0.attn_v", "blk.0.attn_output",
            "blk.0.ffn_norm", "blk.0.ffn_gate", "blk.0.ffn_down", "blk.0.ffn_up",
        )
        header.put("GGUF".encodeToByteArray()).putInt(3).putLong(tensors.size.toLong()).putLong(11)
        key("general.architecture", 8)
        text("llama")
        for ((name, value) in mapOf(
            "context_length" to 512, "block_count" to 1, "embedding_length" to width,
            "feed_forward_length" to width, "attention.head_count" to 1,
        )) {
            key("llama.$name", 4)
            header.putInt(value)
        }
        key("llama.attention.layer_norm_rms_epsilon", 6)
        header.putFloat(1e-5f)
        key("tokenizer.ggml.model", 8)
        text("test")
        key("tokenizer.ggml.tokens", 9)
        header.putInt(8).putLong(width.toLong())
        repeat(width - 1) { text(it.toString(16)) }
        text("<|marker|>")
        key("tokenizer.ggml.token_type", 9)
        header.putInt(5).putLong(width.toLong())
        repeat(width - 1) { header.putInt(1) }
        header.putInt(3)
        key("tokenizer.chat_template", 8)
        text("{% for m in messages %}{{ m.content }}<|marker|>{% endfor %}")

        var size = 0
        for (name in tensors) {
            text("$name.weight")
            val dimensions = if (name.endsWith("_norm")) 1 else 2
            header.putInt(dimensions)
            repeat(dimensions) { header.putLong(width.toLong()) }
            header.putInt(0).putLong(size.toLong())
            size += 4 * width * if (dimensions == 1) 1 else width
        }
        // Unit embeddings, output norm and first output row make token 0 the only likely answer.
        val offset = (header.position() + 31) / 32 * 32
        val bytes = header.array().copyOf(offset + size)
        val weights = ByteBuffer.wrap(bytes, offset, size).order(ByteOrder.LITTLE_ENDIAN)
        repeat(width * width + 2 * width) { weights.putFloat(1f) }
        return bytes
    }

    private fun tinyGguf(
        truncated: Boolean = false,
        splitCount: Short = 1,
        architecture: String = "llama",
    ): ByteArray {
        val buffer = ByteBuffer.allocate(512).order(ByteOrder.LITTLE_ENDIAN)
        fun text(value: String) {
            val bytes = value.encodeToByteArray()
            buffer.putLong(bytes.size.toLong()).put(bytes)
        }
        fun stringPair(key: String, value: String) {
            text(key)
            buffer.putInt(8)
            text(value)
        }
        buffer.put("GGUF".encodeToByteArray()).putInt(3).putLong(1).putLong(4)
        stringPair("general.name", "Проверка 🙂")
        stringPair("general.architecture", architecture)
        text("general.file_type")
        buffer.putInt(4).putInt(0)
        text("split.count")
        buffer.putInt(2).putShort(splitCount)
        text("fixture.weight")
        buffer.putInt(1).putLong(1).putInt(0).putLong(0)
        val dataOffset = (buffer.position() + 31) / 32 * 32
        return buffer.array().copyOf(dataOffset + if (truncated) 3 else 32)
    }
}
