package com.example.native_llama

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class NativeLibInstrumentedTest {
    private val cacheDir = InstrumentationRegistry.getInstrumentation().targetContext.cacheDir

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
