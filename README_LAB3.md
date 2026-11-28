# ЛР3 — DL pipeline, вариант 02_Wine

## Запуск
1. Установить зависимости: `pip install -r requirements.txt` и `pip install -r requirements-lab3.txt`
2. Проверить параметры в `configs/lab3.yaml`.
3. Запустить: `python -m src.lab3_train`
4. Проверка воспроизводимости: `python -m src.lab3_reproducibility`

## Реализация
- MLP: 13 входов -> 64 -> 32 -> 3 класса.
- StandardScaler обучается только на train split, потоково через `partial_fit`.
- Full режим материализует тренировочную выборку.
- Streaming режим читает CSV чанками в IterableDataset/DataLoader.
- Validation используется для early stopping, test — только итоговая оценка.
- Метрики: Accuracy с bootstrap 95% CI, Macro-F1, Balanced Accuracy.
- MLflow experiment: Lab3_Wine.

## Важно
Датасет Wine небольшой (178 объектов). Streaming здесь демонстрирует корректность ограниченной загрузки,
но практическое преимущество по памяти на таком объёме будет небольшим. В отчёте указывай фактически
полученные значения, не подставляй ожидаемые результаты.
