package com.example.native_llama

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

data class GgufInfo(
    val name: String,
    val architecture: String,
    val fileSizeBytes: Long,
    val quantization: String?,
)

/** 0 uses the model's context size. -1 chooses up to four available CPU threads. */
data class ModelLoadOptions(
    val nCtx: Int = 4096,
    val nThreads: Int = -1,
    val nBatch: Int = 512,
    val nUbatch: Int = 256,
) {
    internal fun validate() {
        validateField(nCtx >= 0, "nCtx", "Use 0 or a positive context size")
        validateField(nThreads == -1 || nThreads > 0, "nThreads", "Use -1 or a positive thread count")
        validateField(nBatch > 0, "nBatch", "Use a positive batch size")
        validateField(nUbatch in 1..nBatch, "nUbatch", "Use a microbatch between 1 and nBatch")
    }

    internal fun resolvedThreads(): Int =
        if (nThreads == -1) Runtime.getRuntime().availableProcessors().coerceIn(1, 4) else nThreads
}

/** An app-assigned ID and a readable path to the model's local GGUF file. */
data class ModelSpec(
    val id: String,
    val path: String,
    val options: ModelLoadOptions = ModelLoadOptions(),
) {
    internal fun validate() {
        validateField(id.isNotBlank(), "id", "Use a non-blank model ID")
        validatePath(path)
        options.validate()
    }
}

data class LoadedModel(
    val id: String,
    val nCtx: Int,
    val nThreads: Int,
    val nBatch: Int,
    val nUbatch: Int,
)

sealed interface ModelState {
    data class Loading(val progress: Float) : ModelState
    data class Ready(val model: LoadedModel) : ModelState
    data object Unloading : ModelState
    data class Failed(val error: NativeLlamaException) : ModelState
}

data class ChatTurn(val user: String, val assistant: String)

/** A seed of -1 is random. A limit of -1 uses the remaining context. */
data class GenerationOptions(
    val nPredict: Int = 512,
    val temperature: Float = 0.8f,
    val topP: Float = 0.95f,
    val topK: Int = 40,
    val minP: Float = 0.05f,
    val typicalP: Float = 1f,
    val seed: Long = -1,
    val repeatPenalty: Float = 1f,
    val repeatLastN: Int = 64,
    val frequencyPenalty: Float = 0f,
    val presencePenalty: Float = 0f,
    val stop: List<String> = emptyList(),
) {
    internal fun validate() {
        validateField(nPredict == -1 || nPredict > 0, "nPredict", "Use -1 or a positive token limit")
        validateField(temperature.isFinite() && temperature >= 0, "temperature", "Use a finite nonnegative temperature")
        validateField(topP in 0f..1f, "topP", "Use a probability between 0 and 1")
        validateField(topK >= 0, "topK", "Use a nonnegative candidate count")
        validateField(minP in 0f..1f, "minP", "Use a probability between 0 and 1")
        validateField(typicalP in 0f..1f, "typicalP", "Use a probability between 0 and 1")
        validateField(seed in -1L..4_294_967_294L, "seed", "Use a seed between -1 and 4294967294")
        validateField(repeatPenalty.isFinite() && repeatPenalty > 0, "repeatPenalty", "Use a finite positive penalty")
        validateField(repeatLastN >= -1, "repeatLastN", "Use -1 or a nonnegative token count")
        validateField(frequencyPenalty.isFinite(), "frequencyPenalty", "Use a finite penalty")
        validateField(presencePenalty.isFinite(), "presencePenalty", "Use a finite penalty")
    }
}

/** Previous turns in chronological order, followed by the new question in [prompt]. */
data class GenerationRequest(
    val prompt: String,
    val history: List<ChatTurn> = emptyList(),
    val systemPrompt: String? = null,
    val options: GenerationOptions = GenerationOptions(),
) {
    internal fun snapshot(): GenerationRequest =
        copy(history = history.toList(), options = options.copy(stop = options.stop.filter(String::isNotEmpty)))

    internal fun validate() {
        validateField(prompt.isNotBlank(), "prompt", "Use a non-blank question")
        options.validate()
    }
}

enum class NativeError {
    INVALID_CONFIGURATION,
    FILE_UNREADABLE,
    INVALID_GGUF,
    UNSUPPORTED_MODEL,
    MODEL_LOAD_FAILED,
    CONTEXT_INIT_FAILED,
    MODEL_CONFIGURATION_CHANGED,
    MODEL_UNLOADING,
    CHAT_TEMPLATE_FAILED,
    PROMPT_TOO_LONG,
    DECODE_FAILED,
    OUT_OF_MEMORY,
    CLOSED,
    CANCELLED,
    NATIVE_FAILURE,
}

class NativeLlamaException(
    val code: NativeError,
    message: String,
    val field: String? = null,
    cause: Throwable? = null,
) : RuntimeException(message, cause)

enum class FinishReason {
    END_OF_GENERATION,
    STOP_SEQUENCE,
    TOKEN_LIMIT,
    CONTEXT_LIMIT,
    CANCELLED,
    FAILED,
}

/** TTFT measures processing and prompt evaluation, starting after model loading. */
data class GenerationMetrics(
    val promptTokens: Int = 0,
    val generatedTokens: Int = 0,
    val droppedTurns: Int = 0,
    val timeToFirstTokenMs: Double? = null,
    val tokensPerSecond: Double? = null,
)

sealed interface GenerationState {
    val text: String

    data object Queued : GenerationState {
        override val text: String = ""
    }

    data object LoadingModel : GenerationState {
        override val text: String = ""
    }

    data object ProcessingPrompt : GenerationState {
        override val text: String = ""
    }

    data class Streaming(override val text: String) : GenerationState

    data class Finished(
        override val text: String,
        val reason: FinishReason,
        val metrics: GenerationMetrics = GenerationMetrics(),
        val error: NativeLlamaException? = null,
    ) : GenerationState
}

/** A running request is independent of its subscribers. Call [stop] to cancel the work. */
class GenerationRun internal constructor(initialState: GenerationState = GenerationState.Queued) {
    private val current = MutableStateFlow(initialState)
    internal val cancellation = NativeCancellation()
    val state: StateFlow<GenerationState> = current.asStateFlow()

    /** Request cancellation. The terminal state retains the text emitted up to the stop. */
    fun stop() {
        cancellation.stop()
        current.update {
            when (it) {
                GenerationState.Queued, GenerationState.LoadingModel ->
                    GenerationState.Finished("", FinishReason.CANCELLED)
                else -> it
            }
        }
    }

    internal fun begin(): Boolean {
        val previous = current.value
        return previous !is GenerationState.Finished &&
            current.compareAndSet(previous, GenerationState.ProcessingPrompt)
    }

    internal fun publish(next: GenerationState) {
        current.update { if (it is GenerationState.Finished) it else next }
    }
}

internal fun validatePath(path: String) {
    validateField(path.isNotBlank() && '\u0000' !in path, "path", "Use a readable local file path")
}

private fun validateField(valid: Boolean, field: String, message: String) {
    if (!valid) throw NativeLlamaException(NativeError.INVALID_CONFIGURATION, message, field)
}
