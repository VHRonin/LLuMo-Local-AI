# NativeLib

Мост между Kotlin и llama.cpp v1.1.1 запускает локальные текстовые модели GGUF на CPU. Для начала нужен доступный приложению файл модели с шаблоном чата. Если Android вернул URI со схемой `content://`, сначала скопируйте файл в каталог приложения.

```kotlin
import com.example.native_llama.*
import kotlinx.coroutines.flow.first

val bridge = NativeLib()
val path = "/data/user/0/com.example.llumo/files/chat.gguf"
val model = ModelSpec(id = "chat", path = path)
```

Замените `path` на путь к вашему файлу. В Android его можно получить через `context.filesDir.resolve("chat.gguf").absolutePath`.

[Основные функции](#main-api) · [Параметры и результаты](#options) · [Прежний API](#legacy-api) · [Переход на v1.1.1](#migration) · [Сборка и тесты](#build)

<a id="main-api"></a>
## Основные функции

Один экземпляр `NativeLib` выполняет нативные операции последовательно в фоновом потоке. Примеры ниже рассчитаны на вызов из корутины. Для нового запроса достаточно `generate`. Проверка файла и предварительная загрузка необязательны.

### `inspectModel(path)`

Читает метаданные GGUF без загрузки весов. Возвращает `GgufInfo` с именем, архитектурой, размером в байтах и квантованием, если оно указано. Если имя отсутствует, мост берёт его из имени файла. Успешная проверка заголовка ещё не гарантирует, что модель загрузится.

```kotlin
val info = bridge.inspectModel(path)
println(info.name)
println(info.quantization)
```

### `loadModel(spec)` и `models`

Загружает веса и создаёт контекст. `LoadedModel` содержит фактические параметры контекста. Повторные запросы с тем же `ModelSpec` используют общую загрузку. Перед сменой пути или настроек для уже загруженного `id` вызовите `unloadModel(id)`.

В `bridge.models` доступен `StateFlow` со статусом каждого идентификатора. Возможны `Loading(progress)` с прогрессом от 0 до 1, `Ready(model)`, `Unloading` и `Failed(error)`. После выгрузки запись исчезает.

```kotlin
val loaded = bridge.loadModel(model)
println(loaded.nCtx)
println(bridge.models.value[model.id])
```

### `generate(spec, request)`

Возвращает `GenerationRun` сразу и при необходимости загружает модель. Историю передавайте заново с каждым запросом, от старых пар к новым. Мост делает снимок параметров, подставляет сообщения в шаблон модели и при нехватке места пропускает старые пары целиком. Системное сообщение и текущий вопрос сохраняются.

`run.state` хранит весь накопленный текст. При обновлении интерфейса заменяйте предыдущий текст целиком. Подписчик может пропускать промежуточные состояния. Конечный результат всегда берите из `Finished`.

```kotlin
val request = GenerationRequest(
    prompt = "А что в нём хранится?",
    history = listOf(ChatTurn("Как называется формат?", "GGUF.")),
    systemPrompt = "Отвечай кратко.",
    options = GenerationOptions(nPredict = 128, temperature = 0f),
)
val run = bridge.generate(model, request)
val result = run.state.first { state ->
    if (state is GenerationState.Streaming) println(state.text)
    state is GenerationState.Finished
} as GenerationState.Finished
println(result.text)
println(result.reason)
println(result.metrics)
result.error?.let { println(it.code) }
```

### `run.stop()`

Отменяет один запрос. Отписка от `state` сама по себе генерацию не останавливает. При отмене мост сохраняет уже полученный текст. Для проверки запустите отдельный запрос и остановите его, пока он выполняется.

```kotlin
val anotherRun = bridge.generate(model, GenerationRequest("Продолжи рассказ."))
anotherRun.stop()
val finalState = anotherRun.state.first { it is GenerationState.Finished }
println(finalState.text)
```

### `unloadModel(id)`

Отменяет запросы этой модели и ждёт освобождения контекста и весов. Другие модели остаются доступны. После выгрузки можно использовать тот же `id` с другими настройками.

```kotlin
bridge.unloadModel(model.id)
```

### `close()` и `awaitClosed()`

`close()` отменяет запросы и ставит освобождение всех моделей в очередь. `awaitClosed()` ждёт завершения этой работы. Закрывайте мост, когда его владелец закончил работу. Для следующего сеанса создайте новый экземпляр.

```kotlin
bridge.close()
bridge.awaitClosed()
```

<a id="options"></a>
## Параметры и результаты

### `ModelLoadOptions`

`nCtx` по умолчанию равен 4096. Значение 0 выбирает размер окна из модели и может потребовать много памяти. При `nThreads = -1` мост выбирает от одного до четырёх доступных потоков CPU. Можно явно указать положительное число потоков.

`nBatch` ограничивает число токенов в одном пакете, по умолчанию 512. `nUbatch` ограничивает размер микропакета, по умолчанию 256. Допустимы значения от 1 до `nBatch` включительно.

```kotlin
val small = ModelSpec(
    id = "small",
    path = path,
    options = ModelLoadOptions(nCtx = 2048, nThreads = 2, nBatch = 128, nUbatch = 64),
)
```

### `GenerationOptions`

`nPredict` ограничивает длину ответа в токенах. По умолчанию лимит равен 512. Значение −1 разрешает занять остаток контекста. Когда встречается строка из списка `stop`, мост завершает ответ перед ней, даже если она пришла в нескольких фрагментах. Пустые строки игнорируются.

`temperature = 0f` выбирает самый вероятный токен. Для случайной выборки доступны `topK`, `topP`, `minP`, `typicalP` и `seed`. При `seed = -1` начальное значение генератора выбирается случайно. `repeatPenalty`, `frequencyPenalty` и `presencePenalty` управляют штрафами за повторы. `repeatLastN` задаёт размер окна в токенах. Значение 0 отключает штрафы, а −1 охватывает весь контекст.

```kotlin
val sampling = GenerationOptions(
    nPredict = 256,
    temperature = 0.8f, topK = 40, topP = 0.95f, minP = 0.05f, typicalP = 1f,
    seed = 42, repeatPenalty = 1.1f, repeatLastN = 64,
    frequencyPenalty = 0f, presencePenalty = 0f,
    stop = listOf("<END>"),
)
```

### `GenerationState` и ошибки

До завершения возможны `LoadingModel`, `Queued`, `ProcessingPrompt` и `Streaming`. Причина в `Finished.reason` показывает, почему завершился запрос.

- `END_OF_GENERATION` означает, что модель выдала токен завершения.
- `STOP_SEQUENCE` означает совпадение со строкой остановки.
- `TOKEN_LIMIT` и `CONTEXT_LIMIT` означают исчерпание лимита ответа и окна контекста соответственно.
- `CANCELLED` означает отмену запроса.
- `FAILED` сопровождается исключением в `Finished.error`.

`inspectModel` и `loadModel(spec)` сообщают об ошибках через `NativeLlamaException`. В `generate` проверяйте `Finished.error`. Поле `code` различает, например, `INVALID_GGUF`, `UNSUPPORTED_MODEL`, `PROMPT_TOO_LONG` и `DECODE_FAILED`. При `INVALID_CONFIGURATION` поле `field` указывает проблемный параметр, если он известен.

`GenerationMetrics` содержит число токенов промпта и ответа, количество пропущенных пар `droppedTurns`, время до первого видимого фрагмента в миллисекундах и скорость в токенах в секунду. Время загрузки модели в `timeToFirstTokenMs` не входит.

<a id="legacy-api"></a>
## Прежний API

Пять методов с дескриптором `Long` поддерживают существующий код приложения. Этот вариант хранит историю в мосте. Вызывайте его в фоновом потоке. Примеры этого раздела используют отдельный экземпляр.

### `loadModel(path)`

Загружает веса и возвращает дескриптор. При ошибке возвращает `0L`. Дескриптор принадлежит создавшему его экземпляру `NativeLib`.

```kotlin
val legacy = NativeLib()
val handle = legacy.loadModel(path)
check(handle != 0L)
```

### `startChat(handle, systemPrompt, nCtx)`

Создаёт контекст, запоминает системное сообщение и очищает предыдущую историю. Возвращает `true` при успехе и `false` при ошибке.

```kotlin
check(legacy.startChat(handle, "Отвечай кратко.", 2048))
```

### `generateStreaming(handle, message, nPredict, callback)`

Генерирует ответ с учётом истории. Вызов блокирует поток до завершения. `onToken` получает на этом же потоке очередной фрагмент текста, который может содержать несколько токенов. Здесь `nPredict` должен быть положительным. При пустом сообщении или недействительном дескрипторе метод завершается без вызова `onToken`.

```kotlin
val callback = object : TokenCallback {
    override fun onToken(token: String) {
        print(token)
    }
}
legacy.generateStreaming(handle, "Что такое GGUF?", 32, callback)
```

### `resetChat(handle)`

Останавливает текущую генерацию и очищает историю. Системное сообщение из `startChat` сохраняется.

```kotlin
legacy.resetChat(handle)
```

### `freeModel(handle)`

Сразу делает дескриптор недействительным и отменяет его запросы. Веса освобождаются в фоновой очереди. Повторный вызов для того же дескриптора безопасен. В приложении помещайте освобождение в `finally`.

```kotlin
legacy.freeModel(handle)
legacy.close()
```

<a id="migration"></a>
## Переход на v1.1.1

### Какие версии сравниваем

[Сборка b10415](https://github.com/ggml-org/llama.cpp/releases/tag/b10415) от 13 августа 2026 года соответствует `1d2869c6e54d5003f3927a79efbca0fefa034a6d`. Заметка к этой сборке описывает автоматическое определение типа черновой модели MTP. Мост использует одну текстовую модель.

[Релиз v1.1.1](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1) и [сборка b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977) от 4 декабря 2026 года соответствуют `1579b02545274244eb159d204218d8dfab37baf0`. В релиз вошли ggml 1.2.0, новые архитектуры моделей, исправления KV-кэша и изменения обработки шаблонов чата. Операции группировки эмбеддингов и области внимания для моделей принятия решений этому текстовому API не нужны.

### Что изменилось в мосте

- В [v1.0.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.0.0) удалили устаревшие функции C API. Загрузка через `llama_model_load_from_file` и создание контекста через `llama_init_from_model` сохранились. Теперь модель, контекст, сэмплер и пакет токенов освобождают стандартные C++-обёртки llama.cpp.
- С [v1.1.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0) прежний API пакетов помечен как устаревший. В `llama_session.cpp` вызовы `llama_batch_get_one` и `llama_decode` заменены на [llama_batch_ext и llama_process](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/include/llama.h#L1020-L1113). Позиции идут непрерывно от начала промпта до конца ответа. Мост запрашивает логиты только для предсказания следующего токена.
- В b10415 поле `common_chat_params.prompt` было строкой. Результат [шаблона чата](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/common/chat.h#L305-L329) теперь представлен структурой `common_chat_prompt`. Мост распознаёт служебные токены в разметке шаблона, а фрагменты с `is_input` обрабатывает как текст. Автоматические BOS и EOS добавляются один раз для всего промпта.
- Публичные вызовы Kotlin сохранены. `NativeLib` управляет очередью и жизненным циклом моделей, `NativeBindings` связывает Kotlin с `native_llama.cpp`, а `LlamaSession` отвечает за вычисления.
- Между [этими ревизиями](https://github.com/ggml-org/llama.cpp/compare/1d2869c6e54d5003f3927a79efbca0fefa034a6d...1579b02545274244eb159d204218d8dfab37baf0) версия формата сессии выросла с 9 до 11, отдельной последовательности — с 2 до 4. Мост хранит историю в виде текста, поэтому переносить двоичные файлы сессий не требуется.

<a id="build"></a>
## Сборка и тесты

Модулю нужны Android SDK 36, NDK и CMake 3.22.1. Для сборки приложения `app` дополнительно нужна платформа Android SDK 37.1. Минимальный уровень Android API равен 28. Нативная часть собирает CPU-бэкенд, `llama` и `llama-common` с общей библиотекой `libc++_shared.so`. Поддерживаются одиночные файлы GGUF с текстовой моделью без энкодера. Для Qwen3 без шаблона доступен резервный ChatML.

### Сборка из подмодуля

После клонирования или смены ветки синхронизируйте подмодуль из корня проекта. В этой версии SHA в индексе Git и рабочей папке подмодуля должен совпадать с `1579b02545274244eb159d204218d8dfab37baf0`. После синхронизации можно запускать сборку в Android Studio или через Gradle без `-PllamaCppDir`.

```powershell
$src = "native-llama/src/main/cpp/llama.cpp"
git submodule update --init --checkout -- $src
if ($LASTEXITCODE) { throw "Не удалось обновить подмодуль" }
git ls-files --stage -- $src
git -C $src rev-parse HEAD
.\gradlew.bat :native-llama:testDebugUnitTest :app:assembleDebug
```

### Сборка без переключения подмодуля

Если рабочая папка осталась на старой версии, передайте `-PllamaCppDir` с путём к корню целевых исходников. При наличии коммита в локальной базе Git пример ниже извлекает его в отдельный каталог для сборки и оставляет подмодуль без изменений.

```powershell
$src = "native-llama/src/main/cpp/llama.cpp"
$rev = "1579b02545274244eb159d204218d8dfab37baf0"
$dir = Join-Path $PWD "build/llama-1579b02"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
git -C $src archive -o "$dir.tar" $rev
if ($LASTEXITCODE) { throw "Коммит недоступен" }
tar -xf "$dir.tar" -C $dir
if ($LASTEXITCODE) { throw "Ошибка распаковки" }
.\gradlew.bat "-PllamaCppDir=$dir" :app:assembleDebug
```

Обычная сборка использует `src/main/cpp/llama.cpp`. Указывайте `-PllamaCppDir` при каждом запуске Gradle с отдельной копией. После очистки корневой папки `build` извлеките исходники заново.

В архиве отсутствует каталог `.git`. Если метаданные сборки не заданы явно, CMake укажет `unknown` в поле коммита. Версию библиотеки по-прежнему определяют её исходники.

### Проверки моста

`testDebugUnitTest` проверяет входные параметры, остановку и сборку фрагментов UTF-8. Для проверки JNI подключите устройство или запустите эмулятор. `NativeLibInstrumentedTest` создаёт тестовый GGUF, проверяет чтение метаданных, ошибки, обработку нескольких пакетов и потоковый ответ. Для отдельной копии исходников добавьте тот же параметр `-PllamaCppDir`.

```powershell
.\gradlew.bat :native-llama:connectedDebugAndroidTest
```

Для прогона `LocalModelsSmokeTest` укажите имена доступных тестовому приложению файлов через аргументы инструментальных тестов `qwenFile` и `gemmaFile`. Без обоих аргументов этот тест пропускается.
