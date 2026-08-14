package com.example.llumo.ui

import android.content.Context
import android.net.Uri
import androidx.compose.runtime.mutableStateOf
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.example.llumo.domain.api.ModelInteractor
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class MainViewModel : ViewModel() {
    lateinit var modelInteractor: ModelInteractor
    lateinit var context: Context

    val status = mutableStateOf("Модель не загружена")
    val result = mutableStateOf("")

    fun pickModel(uri: Uri, fileName: String) {
        viewModelScope.launch {
            status.value = "Импорт модели..."
            try {
                importModel(uri, fileName)
                modelInteractor.switchModel(fileName)
                status.value = "Модель загружена: $fileName"
            } catch (e: Exception) {
                status.value = "Ошибка: ${e.message}"
            }
        }
    }

    fun generate(prompt: String) {
        viewModelScope.launch {
            result.value = "Генерация..."
            try {
                modelInteractor.streamCompletion(prompt).collect { text ->
                    result.value = text
                }
            } catch (e: Exception) {
                result.value = "Ошибка: ${e.message}"
            }
        }
    }

    private suspend fun importModel(uri: Uri, fileName: String): String = withContext(Dispatchers.IO) {
        val destFile = File(context.getExternalFilesDir("models"), fileName)
        context.contentResolver.openInputStream(uri)?.use { input ->
            destFile.outputStream().use { output -> input.copyTo(output) }
        }
        destFile.absolutePath
    }

    override fun onCleared() {
        super.onCleared()
        if (::modelInteractor.isInitialized) modelInteractor.release()
    }
}