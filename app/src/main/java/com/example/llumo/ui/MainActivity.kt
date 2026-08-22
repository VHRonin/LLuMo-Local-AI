package com.example.llumo.ui

import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.gestures.scrollable
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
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
import com.example.llumo.ui.theme.LLuMoTheme
import com.example.native_llama.NativeLib

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            val viewModel: MainViewModel = viewModel()

            // remember — создаётся один раз, а не при каждой рекомпозиции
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

            val scrollState = rememberScrollState()

            LLuMoTheme {
                Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
                    ChatScreen(
                        modifier = Modifier.padding(innerPadding).verticalScroll(scrollState),
                        status = viewModel.status.value,
                        result = viewModel.result.value,
                        onPickModel = { launcher.launch(arrayOf("application/octet-stream")) },
                        onGenerate = { prompt -> viewModel.generate(prompt) }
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
    result: String,
    onPickModel: () -> Unit,
    onGenerate: (String) -> Unit
) {
    var prompt by rememberSaveable { mutableStateOf("") }

    Column(modifier = modifier.padding(16.dp)) {
        Text(text = status)
        Button(onClick = onPickModel) { Text("Выбрать GGUF-модель") }

        TextField(value = prompt, onValueChange = { prompt = it }, label = { Text("Промпт") })
        Button(onClick = { onGenerate(prompt) }) { Text("Сгенерировать") }

        Text(text = result)
    }
}

@Preview(showBackground = true)
@Composable
fun ChatScreenPreview() {
    LLuMoTheme {
        ChatScreen(status = "Модель загружена", result = "Пример ответа", onPickModel = {}, onGenerate = {})
    }
}