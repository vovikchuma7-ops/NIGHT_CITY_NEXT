# Подключение русского голоса Piper Irina

1. Активируйте виртуальное окружение проекта: `venv\Scripts\activate`.
2. Установите только Piper, не запускайте установку полного `requirements-optional.txt`:
   `python -m pip install "piper-tts>=1.4.2"`
3. Скопируйте из старой установки NIGHT CITY файл `ru_RU-irina-medium.onnx` в `data\voices\ru_RU-irina-medium.onnx` новой установки. Если рядом есть файл `.onnx.json`, скопируйте и его. Старую папку не удаляйте и не перемещайте.
4. В `config.yaml` уже выставлены `provider: piper`, `piper_enabled: true` и относительный путь к модели.
5. Перезапустите `run.bat`. В журнале должно появиться `Piper preloaded`.

Если модель отсутствует, Piper не заработает: пакет Python сам по себе не содержит голосовую модель.
