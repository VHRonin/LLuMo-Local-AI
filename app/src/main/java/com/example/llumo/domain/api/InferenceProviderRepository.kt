package com.example.llumo.domain.api

import kotlinx.coroutines.flow.Flow

interface InferenceProviderRepository {
    fun streamCompletion(prompt: String): Flow<String>
}