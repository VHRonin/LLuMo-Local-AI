package com.example.llumo.data.impl

import android.content.Context
import com.example.llumo.domain.api.ModelRepository
import com.example.llumo.domain.model.ModelInfo
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

class FileModelRepositoryImpl(private val context: Context) : ModelRepository {
    override suspend fun getAvailableModels(): List<ModelInfo> = withContext(Dispatchers.IO) {
        context.getExternalFilesDir("models")
            ?.listFiles { f -> f.extension == "gguf" }
            ?.map { ModelInfo(id = it.name, displayName = it.nameWithoutExtension) }
            ?: emptyList()
    }

    override suspend fun resolvePath(modelId: String): String =
        File(context.getExternalFilesDir("models"), modelId).absolutePath
}