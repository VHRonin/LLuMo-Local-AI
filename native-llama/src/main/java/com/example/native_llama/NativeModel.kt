package com.example.native_llama

internal class NativeModel private constructor(private var handle: Long) : AutoCloseable {
    fun configure(id: String, options: ModelLoadOptions): LoadedModel {
        val effective = NativeBindings.configure(
            handle, options.nCtx, options.resolvedThreads(), options.nBatch, options.nUbatch,
        )
        return LoadedModel(id, effective[0], effective[1], effective[2], effective[3])
    }

    fun generate(run: GenerationRun, request: GenerationRequest): GenerationState.Finished {
        val output = StreamingText(request.options.stop)
        val start = System.nanoTime()
        var decodeStart = start
        var lastUpdate = start
        var firstTextTime: Double? = null
        var promptTokens = 0
        var generatedTokens = 0
        var droppedTurns = 0
        val callbacks = object : NativeGenerationCallback {
            override fun onPromptReady(tokens: Int, dropped: Int) {
                promptTokens = tokens
                droppedTurns = dropped
                decodeStart = System.nanoTime()
            }

            override fun onToken(piece: ByteArray): Boolean {
                if (run.cancellation.isStopped) return false
                generatedTokens++
                val oldLength = output.length
                output.append(piece)
                if (output.length > oldLength) {
                    val now = System.nanoTime()
                    if (firstTextTime == null || now - lastUpdate >= 32_000_000L) {
                        if (firstTextTime == null) firstTextTime = (now - start) / 1_000_000.0
                        run.publish(GenerationState.Streaming(output.snapshot()))
                        lastUpdate = now
                    }
                }
                return !output.stopped && !run.cancellation.isStopped
            }
        }
        val options = request.options
        val nativeResult = runCatching {
            val history = request.history.flatMap {
                listOf(it.user.encodeToByteArray(), it.assistant.encodeToByteArray())
            }.toTypedArray()
            run.cancellation.withHandle { cancel ->
                NativeBindings.generate(
                    handle, request.systemPrompt?.encodeToByteArray(), history, request.prompt.encodeToByteArray(),
                    options.nPredict, options.temperature, options.topP, options.topK, options.minP,
                    options.typicalP, options.seed, options.repeatPenalty, options.repeatLastN,
                    options.frequencyPenalty, options.presencePenalty, cancel, callbacks,
                )
            }
        }
        val end = System.nanoTime()
        val error = nativeResult.exceptionOrNull()?.let(::asNativeError)
        val cancelled = run.cancellation.isStopped || error?.code == NativeError.CANCELLED
        var reason = when {
            cancelled -> FinishReason.CANCELLED
            error != null -> FinishReason.FAILED
            else -> FinishReason.entries[nativeResult.getOrThrow()]
        }
        if (reason != FinishReason.CANCELLED && reason != FinishReason.FAILED) {
            output.finish()
            if (output.stopped) reason = FinishReason.STOP_SEQUENCE
            if (firstTextTime == null && output.length > 0) firstTextTime = (end - start) / 1_000_000.0
        }
        val generationNs = end - decodeStart
        return GenerationState.Finished(
            output.snapshot(), reason,
            GenerationMetrics(
                promptTokens, generatedTokens, droppedTurns, firstTextTime,
                if (generatedTokens > 0 && generationNs > 0) generatedTokens * 1_000_000_000.0 / generationNs else null,
            ),
            error.takeIf { reason == FinishReason.FAILED },
        )
    }

    override fun close() {
        if (handle == 0L) return
        NativeBindings.releaseModel(handle)
        handle = 0L
    }

    companion object {
        fun inspect(path: String): GgufInfo {
            val metadata = NativeBindings.inspectModel(path.encodeToByteArray())
            return GgufInfo(
                metadata.name.decodeToString().ifBlank { java.io.File(path).nameWithoutExtension },
                metadata.architecture.decodeToString(),
                metadata.fileSizeBytes,
                metadata.quantization?.decodeToString(),
            )
        }

        fun load(path: String, cancel: NativeCancellation, progress: (Float) -> Unit): NativeModel =
            cancel.withHandle {
                NativeModel(NativeBindings.loadModel(path.encodeToByteArray(), it, NativeProgressCallback(progress)))
            }
    }
}

internal class NativeCancellation {
    @Volatile
    var isStopped = false
        private set
    private var nativeHandle = 0L

    @Synchronized
    fun stop() {
        isStopped = true
        if (nativeHandle != 0L) NativeBindings.cancel(nativeHandle)
    }

    fun <T> withHandle(block: (Long) -> T): T {
        val handle = synchronized(this) {
            throwIfStopped()
            NativeBindings.createCancellation().also { nativeHandle = it }
        }
        try {
            return block(handle)
        } finally {
            synchronized(this) {
                nativeHandle = 0L
                NativeBindings.releaseCancellation(handle)
            }
        }
    }

    fun throwIfStopped() {
        if (isStopped) throw NativeLlamaException(NativeError.CANCELLED, "Operation cancelled")
    }
}

internal fun asNativeError(error: Throwable): NativeLlamaException = when (error) {
    is NativeLlamaException -> error
    is NativeBridgeException -> NativeLlamaException(
        NativeError.entries.getOrElse(error.code) { NativeError.NATIVE_FAILURE },
        error.message ?: "Native operation failed",
        cause = error,
    )
    is OutOfMemoryError -> NativeLlamaException(NativeError.OUT_OF_MEMORY, "Insufficient memory", cause = error)
    else -> NativeLlamaException(NativeError.NATIVE_FAILURE, error.message ?: "Native operation failed", cause = error)
}

internal class NativeBridgeException(val code: Int, message: ByteArray) : RuntimeException(message.decodeToString())

internal class NativeMetadata(
    val name: ByteArray,
    val architecture: ByteArray,
    val fileSizeBytes: Long,
    val quantization: ByteArray?,
)

internal fun interface NativeProgressCallback {
    fun onProgress(progress: Float)
}

internal interface NativeGenerationCallback {
    fun onPromptReady(tokens: Int, dropped: Int)
    fun onToken(piece: ByteArray): Boolean
}

internal object NativeBindings {
    init {
        System.loadLibrary("native_llama")
    }

    external fun inspectModel(path: ByteArray): NativeMetadata
    external fun loadModel(path: ByteArray, cancel: Long, progress: NativeProgressCallback): Long
    external fun configure(model: Long, nCtx: Int, nThreads: Int, nBatch: Int, nUbatch: Int): IntArray
    external fun releaseModel(model: Long)
    external fun generate(
        model: Long,
        systemPrompt: ByteArray?,
        history: Array<ByteArray>,
        prompt: ByteArray,
        nPredict: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        minP: Float,
        typicalP: Float,
        seed: Long,
        repeatPenalty: Float,
        repeatLastN: Int,
        frequencyPenalty: Float,
        presencePenalty: Float,
        cancel: Long,
        callback: NativeGenerationCallback,
    ): Int

    external fun createCancellation(): Long
    external fun cancel(handle: Long)
    external fun releaseCancellation(handle: Long)
}
