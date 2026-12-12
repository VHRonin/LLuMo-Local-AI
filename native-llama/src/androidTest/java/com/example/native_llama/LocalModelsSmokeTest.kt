package com.example.native_llama

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/** Opt-in test. Supply the two GGUF paths as instrumentation arguments. */
@RunWith(AndroidJUnit4::class)
class LocalModelsSmokeTest {
    @Test
    fun qwenAndGemmaChat() = runBlocking {
        val args = InstrumentationRegistry.getArguments()
        val qwenPath = args.getString("qwenFile")
        val gemmaPath = args.getString("gemmaFile")
        assumeTrue("Supply qwenFile and gemmaFile to run the real-model test", qwenPath != null && gemmaPath != null)
        val filesDir = InstrumentationRegistry.getInstrumentation().targetContext.filesDir
        val qwen = ModelSpec("qwen", filesDir.resolve(checkNotNull(qwenPath)).absolutePath, testOptions)
        val gemma = ModelSpec("gemma", filesDir.resolve(checkNotNull(gemmaPath)).absolutePath, testOptions)
        val bridge = NativeLib()
        try {
            val first = exerciseModel(bridge, qwen, emptyList())
            exerciseModel(bridge, gemma, listOf(first))
            assertTrue(File(qwen.path).isFile && File(gemma.path).isFile)
            checkLegacyCalls(bridge, qwen.path)
        } finally {
            bridge.close()
            bridge.awaitClosed()
        }
    }

    private suspend fun exerciseModel(bridge: NativeLib, spec: ModelSpec, history: List<ChatTurn>): ChatTurn {
        val metadata = bridge.inspectModel(spec.path)
        assertTrue(metadata.fileSizeBytes > 0)
        bridge.loadModel(spec)
        assertTrue(bridge.models.value[spec.id] is ModelState.Ready)

        val first = GenerationRequest(
            prompt = "My test word is river. Acknowledge it briefly.",
            history = history,
            systemPrompt = "Answer in one short English sentence.",
            options = GenerationOptions(nPredict = 32, temperature = 0f, seed = 42),
        )
        val answer = answer(bridge.generate(spec, first))
        val turn = ChatTurn(first.prompt, answer.text)
        val second = first.copy(prompt = "What was my test word?", history = history + turn)
        val secondAnswer = answer(bridge.generate(spec, second))
        val retry = answer(bridge.generate(spec, second))
        assertEquals(secondAnswer.text, retry.text)
        Log.i("LLuMoSmoke", "${metadata.name}: ${secondAnswer.text} ${secondAnswer.metrics}")

        val oversized = second.copy(history = List(12) {
            ChatTurn("Earlier question ".repeat(20), "Earlier answer ".repeat(20))
        } + turn)
        assertTrue(answer(bridge.generate(spec, oversized)).metrics.droppedTurns > 0)

        val longRequest = first.copy(
            prompt = "Write a numbered list of 300 different animals, one on each line. Keep listing animals.",
            systemPrompt = "Follow the user's format and produce the entire list.",
            options = first.options.copy(nPredict = -1),
        )
        val run = bridge.generate(spec, longRequest)
        val partial = withTimeout(180_000) {
            run.state.first { it is GenerationState.Streaming || it is GenerationState.Finished }
        }
        assertTrue("The model should stream before it finishes", partial is GenerationState.Streaming)
        run.stop()
        val stopped = finish(run)
        assertEquals(FinishReason.CANCELLED, stopped.reason)
        assertTrue(stopped.text.startsWith(partial.text))

        bridge.unloadModel(spec.id)
        assertFalse(spec.id in bridge.models.value)
        bridge.loadModel(spec)
        assertTrue(bridge.models.value[spec.id] is ModelState.Ready)
        bridge.unloadModel(spec.id)
        return turn
    }

    private fun checkLegacyCalls(bridge: NativeLib, path: String) {
        val handle = bridge.loadModel(path)
        assertNotEquals(0L, handle)
        try {
            assertTrue(bridge.startChat(handle, "Keep answers short.", 512))
            val text = StringBuilder()
            bridge.generateStreaming(handle, "Name an animal.", 16, object : TokenCallback {
                override fun onToken(token: String) {
                    text.append(token)
                }
            })
            assertTrue(text.isNotBlank())
            bridge.resetChat(handle)
        } finally {
            bridge.freeModel(handle)
            bridge.freeModel(handle)
        }
    }

    private suspend fun answer(run: GenerationRun): GenerationState.Finished {
        val terminal = finish(run)
        assertTrue(terminal.error?.message, terminal.error == null)
        assertTrue(terminal.text.isNotBlank())
        assertTrue(terminal.metrics.promptTokens > 0)
        assertTrue(terminal.metrics.generatedTokens > 0)
        assertTrue(checkNotNull(terminal.metrics.timeToFirstTokenMs) >= 0)
        assertTrue(checkNotNull(terminal.metrics.tokensPerSecond) > 0)
        return terminal
    }

    private suspend fun finish(run: GenerationRun): GenerationState.Finished = withTimeout(180_000) {
        run.state.first { it is GenerationState.Finished } as GenerationState.Finished
    }

    private companion object {
        val testOptions = ModelLoadOptions(nCtx = 512, nThreads = 1, nBatch = 128, nUbatch = 64)
    }
}
