package com.example.llumo.domain.api

interface LocalModelManager {
    suspend fun switchModel(modelPath: String)
    fun release()
}