package com.example.llumo.domain.api

import kotlinx.coroutines.flow.Flow

interface ModelInteractor {
    suspend fun switchModel(modelId: String)
    fun streamCompletion(prompt: String): Flow<String>
    fun release()
}