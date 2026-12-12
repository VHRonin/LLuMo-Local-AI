package com.example.native_llama

import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking

/** Owns local GGUF models and serializes native work off the caller's thread. */
class NativeLib : AutoCloseable {
    private val lock = Any()
    private val worker = ThreadPoolExecutor(
        0, 1, 15, TimeUnit.SECONDS, LinkedBlockingQueue(),
        { task -> Thread(task, "LLuMo CPU inference").apply { isDaemon = true } },
    )
    private val resident = mutableMapOf<String, ModelEntry>()
    private val legacy = mutableMapOf<Long, LegacyEntry>()
    private val currentModels = MutableStateFlow<Map<String, ModelState>>(emptyMap())
    private val closed = CompletableDeferred<Unit>()
    private var closing = false

    /** An ID absent from this state is unloaded. Progress is between 0 and 1. */
    val models: StateFlow<Map<String, ModelState>> = currentModels.asStateFlow()

    /** Reads GGUF metadata from a local path without loading weights. */
    suspend fun inspectModel(path: String): GgufInfo {
        validatePath(path)
        val result = synchronized(lock) {
            requireOpen()
            submit { NativeModel.inspect(path) }
        }
        return result.await()
    }

    /** Concurrent requests for the same spec share one load. Unload before changing its spec. */
    suspend fun loadModel(spec: ModelSpec): LoadedModel {
        spec.validate()
        return synchronized(lock) { ensureModel(spec).ready }.await()
    }

    /** Cancels the model's requests and waits for its weights and context to be released. */
    suspend fun unloadModel(id: String) {
        val completion = synchronized(lock) {
            val entry = resident[id]
            if (entry == null) {
                setState(id, null)
                return
            }
            if (closing) return@synchronized closed
            entry.unloading?.let { return@synchronized it }
            val done = CompletableDeferred<Unit>()
            entry.unloading = done
            entry.cancel()
            worker.execute {
                try {
                    entry.model?.close()
                } finally {
                    synchronized(lock) {
                        resident.remove(id)
                        setState(id, null)
                    }
                    done.complete(Unit)
                }
            }
            setState(id, ModelState.Unloading)
            done
        }
        completion.await()
    }

    /** Starts a request with an immutable snapshot of its inputs, loading the model if necessary. */
    fun generate(spec: ModelSpec, request: GenerationRequest): GenerationRun {
        return try {
            spec.validate()
            val input = request.snapshot().also { it.validate() }
            synchronized(lock) {
                val entry = ensureModel(spec)
                val phase = if (currentModels.value[spec.id] is ModelState.Ready) {
                    GenerationState.Queued
                } else {
                    GenerationState.LoadingModel
                }
                val run = GenerationRun(phase)
                entry.runs.add(run)
                worker.execute {
                    try {
                        if (run.begin()) {
                            entry.failure?.let { throw it }
                            run.publish(checkNotNull(entry.model).generate(run, input))
                        }
                    } catch (error: Throwable) {
                        run.publish(finishWithError(error, run.state.value.text))
                    } finally {
                        synchronized(lock) { entry.runs.remove(run) }
                    }
                }
                run
            }
        } catch (error: Exception) {
            GenerationRun(finishWithError(error))
        }
    }

    /** Requests cancellation and release without blocking the calling thread. */
    override fun close() {
        synchronized(lock) {
            if (closing) return
            closing = true
            val modelEntries = resident.values.toList()
            val legacyEntries = legacy.values.toList()
            modelEntries.forEach(ModelEntry::cancel)
            legacyEntries.forEach(LegacyEntry::cancel)
            worker.execute {
                try {
                    modelEntries.forEach { it.model?.close() }
                    legacyEntries.forEach { it.model?.close() }
                    synchronized(lock) {
                        resident.clear()
                        legacy.clear()
                        currentModels.value = emptyMap()
                    }
                    closed.complete(Unit)
                } catch (error: Throwable) {
                    closed.completeExceptionally(asNativeError(error))
                }
            }
            worker.shutdown()
        }
    }

    /** Waits for [close] to finish. */
    suspend fun awaitClosed() = closed.await()

    /** Blocking compatibility API. Call from a background thread. */
    fun loadModel(path: String): Long = try {
        validatePath(path)
        val result = synchronized(lock) {
            requireOpen()
            val id = nextLegacyId.incrementAndGet()
            val entry = LegacyEntry()
            legacy[id] = entry
            submit {
                try {
                    entry.model = NativeModel.load(path, entry.loading) {}
                    entry.loading.throwIfStopped()
                    id
                } catch (error: Throwable) {
                    entry.model?.close()
                    synchronized(lock) { legacy.remove(id) }
                    throw error
                }
            }
        }
        runBlocking { result.await() }
    } catch (_: Exception) {
        0L
    }

    /** Initializes or clears the conversation associated with a legacy handle. */
    fun startChat(handle: Long, systemPrompt: String, nCtx: Int): Boolean {
        return try {
            val options = ModelLoadOptions(nCtx = nCtx, nThreads = 4, nBatch = 512, nUbatch = 512)
            options.validate()
            val result = synchronized(lock) {
                val entry = legacy[handle] ?: return false
                if (closing) return false
                entry.stopRuns()
                submit {
                    entry.started = false
                    entry.history.clear()
                    checkNotNull(entry.model).configure(handle.toString(), options)
                    entry.systemPrompt = systemPrompt
                    entry.started = true
                }
            }
            runBlocking { result.await() }
            true
        } catch (_: Exception) {
            false
        }
    }

    /** Clears the legacy history and keeps its model and system prompt. */
    fun resetChat(handle: Long) {
        val result = synchronized(lock) {
            val entry = legacy[handle] ?: return
            if (closing) return
            entry.stopRuns()
            submit { entry.history.clear() }
        }
        runBlocking { result.await() }
    }

    /** Blocking compatibility API. Invokes the callback on the calling thread. */
    fun generateStreaming(handle: Long, message: String, nPredict: Int, callback: TokenCallback) {
        if (nPredict <= 0 || message.isBlank()) return
        val run = synchronized(lock) {
            val entry = legacy[handle] ?: return
            if (closing) return
            val request = GenerationRun()
            entry.runs.add(request)
            worker.execute {
                try {
                    if (request.begin()) {
                        if (!entry.started) {
                            request.publish(GenerationState.Finished("", FinishReason.CANCELLED))
                        } else {
                            val input = GenerationRequest(
                                prompt = message,
                                history = entry.history,
                                systemPrompt = entry.systemPrompt,
                                options = legacySampling.copy(nPredict = nPredict),
                            )
                            val result = checkNotNull(entry.model).generate(request, input)
                            if (result.reason != FinishReason.CANCELLED &&
                                (result.reason != FinishReason.FAILED || result.text.isNotEmpty())
                            ) {
                                entry.history.add(ChatTurn(message, result.text))
                            }
                            request.publish(result)
                        }
                    }
                } catch (error: Throwable) {
                    request.publish(finishWithError(error, request.state.value.text))
                } finally {
                    synchronized(lock) { entry.runs.remove(request) }
                }
            }
            request
        }
        try {
            runBlocking {
                var delivered = 0
                run.state.first { state ->
                    if (state.text.length > delivered) {
                        callback.onToken(state.text.substring(delivered))
                        delivered = state.text.length
                    }
                    state is GenerationState.Finished
                }
            }
        } finally {
            run.stop()
        }
    }

    /** Invalidates a legacy handle immediately and releases it after its current native work. */
    fun freeModel(handle: Long) {
        synchronized(lock) {
            if (closing) return
            val entry = legacy.remove(handle) ?: return
            entry.cancel()
            worker.execute { entry.model?.close() }
        }
    }

    private fun ensureModel(spec: ModelSpec): ModelEntry {
        requireOpen()
        resident[spec.id]?.let { entry ->
            if (entry.unloading != null) {
                throw NativeLlamaException(NativeError.MODEL_UNLOADING, "Wait for the model to unload")
            }
            if (entry.spec != spec) {
                throw NativeLlamaException(
                    NativeError.MODEL_CONFIGURATION_CHANGED, "Unload the model before changing its path or load options",
                )
            }
            return entry
        }
        val entry = ModelEntry(spec)
        resident[spec.id] = entry
        worker.execute { initialize(entry) }
        setState(spec.id, ModelState.Loading(0f))
        return entry
    }

    private fun initialize(entry: ModelEntry) {
        val spec = entry.spec
        var progressPercent = 0
        try {
            val model = NativeModel.load(spec.path, entry.loading) { progress ->
                val percent = (progress.coerceIn(0f, 1f) * 100).toInt()
                if (percent > progressPercent) {
                    progressPercent = percent
                    synchronized(lock) {
                        if (!closing && entry.unloading == null) setState(spec.id, ModelState.Loading(percent / 100f))
                    }
                }
            }
            entry.model = model
            entry.loading.throwIfStopped()
            val loaded = model.configure(spec.id, spec.options)
            synchronized(lock) {
                entry.loading.throwIfStopped()
                setState(spec.id, ModelState.Ready(loaded))
                entry.ready.complete(loaded)
            }
        } catch (failure: Throwable) {
            entry.model?.close()
            entry.model = null
            val error = asNativeError(failure)
            entry.failure = error
            synchronized(lock) {
                if (!closing && entry.unloading == null) {
                    resident.remove(spec.id)
                    setState(spec.id, ModelState.Failed(error))
                }
                entry.ready.completeExceptionally(error)
            }
        }
    }

    private fun setState(id: String, state: ModelState?) {
        currentModels.value = if (state == null) currentModels.value - id else currentModels.value + (id to state)
    }

    private fun requireOpen() {
        if (closing) throw NativeLlamaException(NativeError.CLOSED, "The bridge is closed")
    }

    private fun <T> submit(block: () -> T): CompletableDeferred<T> {
        val result = CompletableDeferred<T>()
        worker.execute {
            try {
                result.complete(block())
            } catch (error: Throwable) {
                result.completeExceptionally(asNativeError(error))
            }
        }
        return result
    }

    private class ModelEntry(val spec: ModelSpec) {
        val ready = CompletableDeferred<LoadedModel>()
        val loading = NativeCancellation()
        val runs = mutableSetOf<GenerationRun>()
        var unloading: CompletableDeferred<Unit>? = null
        var model: NativeModel? = null
        var failure: NativeLlamaException? = null

        fun cancel() {
            loading.stop()
            runs.toList().forEach(GenerationRun::stop)
        }
    }

    private class LegacyEntry {
        val loading = NativeCancellation()
        val runs = mutableSetOf<GenerationRun>()
        val history = mutableListOf<ChatTurn>()
        var model: NativeModel? = null
        var started = false
        var systemPrompt = ""

        fun stopRuns() = runs.toList().forEach(GenerationRun::stop)

        fun cancel() {
            loading.stop()
            stopRuns()
        }
    }

    private companion object {
        val nextLegacyId = AtomicLong()
        val legacySampling = GenerationOptions(
            temperature = 0.7f, topP = 0.9f, minP = 0f, repeatPenalty = 1.3f,
        )

        fun finishWithError(error: Throwable, text: String = ""): GenerationState.Finished {
            val typed = asNativeError(error)
            return if (typed.code == NativeError.CANCELLED) {
                GenerationState.Finished(text, FinishReason.CANCELLED)
            } else {
                GenerationState.Finished(text, FinishReason.FAILED, error = typed)
            }
        }
    }
}
