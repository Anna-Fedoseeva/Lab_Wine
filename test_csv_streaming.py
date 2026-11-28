import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

from src.config import load_config
from src.data import (
    get_split_indices,
    iter_csv_train_batches,
    load_csv_rows_by_indices,
)
from src.pipeline import create_streaming_components


config = load_config()

train_indices, test_indices = get_split_indices(
    path=config.data.path,
    target_column=config.data.target_column,
    test_size=config.data.test_size,
    random_state=config.data.random_state,
)

# Тестовая выборка загружается отдельно
X_test, y_test = load_csv_rows_by_indices(
    path=config.data.path,
    target_column=config.data.target_column,
    selected_indices=test_indices,
    chunk_size=config.training.chunk_size,
)

# Создаём потоковые компоненты
scaler, classifier = create_streaming_components(config.training.random_seed)

# Первый проход по CSV: рассчитываем статистики масштабирования
for X_batch, y_batch in iter_csv_train_batches(
    config.data.path,
    config.data.target_column,
    train_indices,
    config.training.chunk_size,
):
    scaler.partial_fit(X_batch)

# Получаем список всех классов из целевого столбца
classes = sorted(
    pd.read_csv(
        config.data.path,
        usecols=[config.data.target_column],
    )[config.data.target_column].unique()
)

# Второй проход: обучаем классификатор
for i, (X_batch, y_batch) in enumerate(
    iter_csv_train_batches(
        config.data.path,
        config.data.target_column,
        train_indices,
        config.training.chunk_size,
    )
):
    X_scaled = scaler.transform(X_batch)

    if i == 0:
        classifier.partial_fit(
            X_scaled,
            y_batch,
            classes=classes,
        )
    else:
        classifier.partial_fit(X_scaled, y_batch)

# Оценка на отложенной тестовой выборке
X_test_scaled = scaler.transform(X_test)
predictions = classifier.predict(X_test_scaled)

print("Потоковое обучение непосредственно из CSV завершено!")
print("Обучающих объектов:", len(train_indices))
print("Тестовых объектов:", len(y_test))
print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
print(
    "Macro-F1:",
    round(f1_score(y_test, predictions, average="macro"), 4),
)
print(
    "Balanced Accuracy:",
    round(balanced_accuracy_score(y_test, predictions), 4),
)
