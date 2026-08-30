package com.example.llumo.ui

import android.content.Context
import android.net.Uri
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.example.llumo.domain.api.ModelInteractor
import com.example.llumo.domain.model.ChatMessage
import com.example.llumo.domain.model.Role
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class MainViewModel : ViewModel() {
    lateinit var modelInteractor: ModelInteractor
    lateinit var context: Context

    val status = mutableStateOf("Модель не загружена")
    val messages = mutableStateListOf<ChatMessage>()

    private val defaultSystemPrompt = "You are a helpful assistant."

    fun pickModel(uri: Uri, fileName: String) {
        viewModelScope.launch {
            status.value = "Импорт модели..."
            try {
                importModel(uri, fileName)
                modelInteractor.switchModel(fileName)
                modelInteractor.startNewChat(defaultSystemPrompt)
                messages.clear()
                status.value = "Модель загружена: $fileName"
            } catch (e: Exception) {
                status.value = "Ошибка: ${e.message}"
            }
        }
    }

    fun newChat() {
        messages.clear()
        modelInteractor.startNewChat(defaultSystemPrompt)
    }

    fun send(text: String) {
        if (text.isBlank()) return
        messages.add(ChatMessage(Role.USER, text))
        val assistantIndex = messages.size
        messages.add(ChatMessage(Role.ASSISTANT, ""))

        viewModelScope.launch {
            try {
                modelInteractor.streamCompletion(text).collect { token ->
                    val current = messages[assistantIndex]
                    messages[assistantIndex] = current.copy(content = current.content + token)
                }
            } catch (e: Exception) {
                val current = messages[assistantIndex]
                messages[assistantIndex] = current.copy(content = current.content + "\n[Ошибка: ${e.message}]")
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