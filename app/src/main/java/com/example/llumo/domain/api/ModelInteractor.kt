package com.example.llumo.domain.api

import kotlinx.coroutines.flow.Flow

interface ModelInteractor {
    suspend fun switchModel(modelId: String)
    fun startNewChat(systemPrompt: String)
    fun streamCompletion(prompt: String): Flow<String>
    fun release()
}