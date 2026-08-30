package com.example.llumo.ui

import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.*
import androidx.compose.material3.Button
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextField
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.llumo.data.impl.FileModelRepositoryImpl
import com.example.llumo.data.impl.LocalLlamaRepositoryImpl
import com.example.llumo.domain.impl.ModelInteractorImpl
import com.example.llumo.domain.model.ChatMessage
import com.example.llumo.domain.model.Role
import com.example.llumo.ui.theme.LLuMoTheme
import com.example.native_llama.NativeLib

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            val viewModel: MainViewModel = viewModel()

            val modelInteractor = remember {
                val bridge = LocalLlamaRepositoryImpl(NativeLib())
                ModelInteractorImpl(FileModelRepositoryImpl(applicationContext), bridge, bridge)
            }
            viewModel.modelInteractor = modelInteractor
            viewModel.context = applicationContext

            val launcher = rememberLauncherForActivityResult(
                ActivityResultContracts.OpenDocument()
            ) { uri: Uri? ->
                uri?.let { viewModel.pickModel(it, "Qwen3-0.6B-Q2_K.gguf") }
            }

            LLuMoTheme {
                Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
                    ChatScreen(
                        modifier = Modifier.padding(innerPadding),
                        status = viewModel.status.value,
                        messages = viewModel.messages,
                        onPickModel = { launcher.launch(arrayOf("application/octet-stream")) },
                        onNewChat = { viewModel.newChat() },
                        onSend = { text -> viewModel.send(text) }
                    )
                }
            }
        }
    }
}

@Composable
fun ChatScreen(
    modifier: Modifier = Modifier,
    status: String,
    messages: List<ChatMessage>,
    onPickModel: () -> Unit,
    onNewChat: () -> Unit,
    onSend: (String) -> Unit
) {
    var prompt by rememberSaveable { mutableStateOf("") }

    Column(modifier = modifier.fillMaxSize().padding(16.dp)) {
        Text(text = status)

        Row {
            Button(onClick = onPickModel) { Text("Выбрать GGUF-модель") }
            Button(onClick = onNewChat) { Text("Новый чат") }
        }

        LazyColumn(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            items(messages) { message ->
                val prefix = when (message.role) {
                    Role.USER -> "Вы: "
                    Role.ASSISTANT -> "Модель: "
                    Role.SYSTEM -> "Система: "
                }
                Text(text = prefix + message.content)
            }
        }

        Row(modifier = Modifier.fillMaxWidth()) {
            TextField(
                value = prompt,
                onValueChange = { prompt = it },
                label = { Text("Сообщение") },
                modifier = Modifier.weight(1f)
            )
            Button(onClick = {
                onSend(prompt)
                prompt = ""
            }) { Text("Отправить") }
        }
    }
}

@Preview(showBackground = true)
@Composable
fun ChatScreenPreview() {
    LLuMoTheme {
        ChatScreen(
            status = "Модель загружена",
            messages = listOf(
                ChatMessage(Role.USER, "Привет!"),
                ChatMessage(Role.ASSISTANT, "Привет, чем помочь?")
            ),
            onPickModel = {},
            onNewChat = {},
            onSend = {}
        )
    }
}