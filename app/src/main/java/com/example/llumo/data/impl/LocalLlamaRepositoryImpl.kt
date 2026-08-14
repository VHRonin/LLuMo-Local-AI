package com.example.llumo.data.impl

import com.example.llumo.domain.api.InferenceProviderRepository
import com.example.llumo.domain.api.LocalModelManager
import com.example.native_llama.NativeLib
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.withContext

class LocalLlamaRepositoryImpl(private val bridge: NativeLib) : InferenceProviderRepository, LocalModelManager {
    private var handle: Long = 0

    override suspend fun switchModel(modelPath: String) = withContext(Dispatchers.IO) {
        if (handle != 0L) bridge.freeModel(handle)
        handle = bridge.loadModel(modelPath)
        require(handle != 0L) { "Не удалось загрузить модель: $modelPath" }
    }

    override fun streamCompletion(prompt: String): Flow<String> = flow {
        emit(withContext(Dispatchers.IO) { bridge.generate(handle, prompt) })
    }

    override fun release() {
        if (handle != 0L) { bridge.freeModel(handle); handle = 0 }
    }
}