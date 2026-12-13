# Воспроизведение

[Запуск из исходных файлов](../README.md#как-получить-answercsv) скачивает зафиксированные ревизии базовых моделей, строит группы и фолды, обучает BERT и адаптеры Qwen и сохраняет `answer.csv`. Полное обучение занимает несколько часов. Повторный запуск в той же рабочей папке переиспользует завершённые контрольные точки. Для уже скачанных моделей можно добавить `--offline`.

В `train.csv`, `val.csv` и `test.csv` нужны `chat_id`, `vertical` и `payload`. Для train и val также нужен `target`. В `payload` значение `side=false` соответствует покупателю.

```bash
# Короткий запуск с шагом обучения и оценкой для каждого типа модели
python -m avito_qa smoke --data ../avito-data --work ../avito-work

# Инференс после полного обучения
python -m avito_qa predict --data ../avito-data --work ../avito-work --out answer.csv

# Оценка на внешних фолдах 0 и 1 после полного обучения
python -m avito_qa evaluate --data ../avito-data --work ../avito-work

# Сборка на CPU из ранее рассчитанных вероятностей
python -m avito_qa replay --data ../avito-data --bank ../avito-work/scores.json.gz --out answer.csv

# Проверки на искусственных примерах
python -m pip install pytest
python -m pytest -q
```

В лучшем файле было 3 349 строк, включая 1 216 цен и 2 133 `NONE`. Ключ `--strict` сверяет с SHA-256 исходной отправки. Проверка пройдена при инференсе из обученных весов. При полном повторном обучении результат может отличаться из-за BF16 и версии CUDA.

```text
e158c8b96ed74f557f890a26b6d02a6d493c0249db620785c1abb78a05cdc87d
```
