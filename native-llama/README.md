# native-llama

Модуль запускает локальные текстовые модели GGUF на CPU через llama.cpp v1.1.1 (`1579b02`). Для работы из Kotlin используйте `NativeLib`.

Руководство по NativeLib доступно в [Markdown](docs/native-lib.md) и [HTML](docs/native-lib.html). В нём собраны примеры для обоих вариантов API, изменения при переходе с b10415 и команды сборки.

После клонирования или смены ветки выполните из корня проекта `git submodule update --init --checkout -- native-llama/src/main/cpp/llama.cpp`. Затем проект можно собрать в Android Studio без дополнительных параметров. В [инструкции по сборке](docs/native-lib.md#build) также описана работа с отдельной копией исходников.
