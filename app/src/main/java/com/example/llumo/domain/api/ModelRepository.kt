package com.example.llumo.domain.api

import com.example.llumo.domain.model.ModelInfo

interface ModelRepository {
    suspend fun getAvailableModels(): List<ModelInfo>
    suspend fun resolvePath(modelId: String): String
}