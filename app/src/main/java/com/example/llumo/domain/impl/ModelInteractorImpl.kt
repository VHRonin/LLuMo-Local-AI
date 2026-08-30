package com.example.llumo.domain.impl

import com.example.llumo.domain.api.InferenceProviderRepository
import com.example.llumo.domain.api.LocalModelManager
import com.example.llumo.domain.api.ModelInteractor
import com.example.llumo.domain.api.ModelRepository
import kotlinx.coroutines.flow.Flow

class ModelInteractorImpl(
    private val modelRepository: ModelRepository,
    private val localModelManager: LocalModelManager,
    private val inferenceProvider: InferenceProviderRepository
) : ModelInteractor {

    override suspend fun switchModel(modelId: String) {
        val path = modelRepository.resolvePath(modelId)
        localModelManager.switchModel(path)
    }

    override fun startNewChat(systemPrompt: String) {
        inferenceProvider.startNewChat(systemPrompt)
    }

    override fun streamCompletion(prompt: String): Flow<String> =
        inferenceProvider.streamCompletion(prompt)

    override fun release() {
        localModelManager.release()
    }
}