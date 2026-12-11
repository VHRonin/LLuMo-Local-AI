package com.example.native_llama

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Test

class NativeInputsTest {
    @Test
    fun acceptsDocumentedLimits() {
        ModelLoadOptions(nCtx = 0, nThreads = -1, nBatch = 3, nUbatch = 3).validate()
        GenerationOptions(
            nPredict = -1, seed = 4_294_967_294L, temperature = 0f, topP = 0f,
            topK = 0, typicalP = 1f, repeatLastN = -1, frequencyPenalty = -0.5f,
        ).validate()
    }

    @Test
    fun rejectsInvalidSettingsWithTheirField() {
        val errors = mapOf<String, () -> Unit>(
            "nThreads" to { ModelLoadOptions(nThreads = 0).validate() },
            "nUbatch" to { ModelLoadOptions(nBatch = 64, nUbatch = 65).validate() },
            "nPredict" to { GenerationOptions(nPredict = 0).validate() },
            "seed" to { GenerationOptions(seed = 4_294_967_295L).validate() },
            "temperature" to { GenerationOptions(temperature = Float.POSITIVE_INFINITY).validate() },
            "minP" to { GenerationOptions(minP = Float.NaN).validate() },
            "repeatPenalty" to { GenerationOptions(repeatPenalty = 0f).validate() },
            "prompt" to { GenerationRequest(" ").validate() },
        )
        errors.forEach { (field, call) ->
            val error = assertThrows(NativeLlamaException::class.java) { call() }
            assertEquals(NativeError.INVALID_CONFIGURATION, error.code)
            assertEquals(field, error.field)
        }
    }

    @Test
    fun snapshotsMutableInputAndIgnoresEmptyStops() {
        val history = mutableListOf(ChatTurn("Hello", "Hi"))
        val stops = mutableListOf("", " END")
        val request = GenerationRequest("Next", history, options = GenerationOptions(stop = stops)).snapshot()
        history.clear()
        stops.clear()
        assertEquals(listOf(ChatTurn("Hello", "Hi")), request.history)
        assertEquals(listOf(" END"), request.options.stop)
    }

    @Test
    fun queuedRunStopsBeforeWorkCanStart() {
        val run = GenerationRun(GenerationState.LoadingModel)
        run.stop()
        assertFalse(run.begin())
        run.publish(GenerationState.Streaming("late"))
        assertEquals(GenerationState.Finished("", FinishReason.CANCELLED), run.state.value)
    }
}
