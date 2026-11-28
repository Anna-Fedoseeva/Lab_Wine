import gc
import threading
import time

import psutil
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)

from src.config import load_config
from src.data import (
    get_split_indices,
    iter_csv_train_batches,
    load_csv_rows_by_indices,
    load_data,
    split_data,
)
from src.pipeline import (
    create_pipeline,
    create_streaming_components,
)


config = load_config()
process = psutil.Process()


def measure(func):
    """Измеряет время и дополнительную пиковую память."""
    baseline_memory = process.memory_info().rss
    peak_memory = [baseline_memory]
    stop_event = threading.Event()

    def monitor():
        while not stop_event.is_set():
            current_memory = process.memory_info().rss
            peak_memory[0] = max(peak_memory[0], current_memory)
            time.sleep(0.001)

    monitor_thread = threading.Thread(target=monitor)
    monitor_thread.start()

    start_time = time.perf_counter()

    try:
        result = func()
    finally:
        elapsed = time.perf_counter() - start_time
        stop_event.set()
        monitor_thread.join()

    additional_memory_mb = (peak_memory[0] - baseline_memory) / (1024**2)

    return result, elapsed, additional_memory_mb


def run_full_mode():
    """Полная загрузка данных и обычное обучение."""
    X, y = load_data(
        config.data.path,
        config.data.target_column,
    )

    X_train, X_test, y_train, y_test = split_data(
        X,
        y,
        config.data.test_size,
        config.data.random_state,
    )

    model = create_pipeline(config.training.random_seed)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "macro_f1": f1_score(y_test, predictions, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
    }


def run_streaming_mode():
    """Обучение с чтением CSV порциями."""
    train_indices, test_indices = get_split_indices(
        path=config.data.path,
        target_column=config.data.target_column,
        test_size=config.data.test_size,
        random_state=config.data.random_state,
    )

    X_test, y_test = load_csv_rows_by_indices(
        path=config.data.path,
        target_column=config.data.target_column,
        selected_indices=test_indices,
        chunk_size=config.training.chunk_size,
    )

    scaler, classifier = create_streaming_components(config.training.random_seed)

    # Первый проход: рассчитываем параметры масштабирования.
    for X_batch, y_batch in iter_csv_train_batches(
        config.data.path,
        config.data.target_column,
        train_indices,
        config.training.chunk_size,
    ):
        scaler.partial_fit(X_batch)

    # Определяем классы.
    classes = pd.read_csv(
        config.data.path,
        usecols=[config.data.target_column],
    )[config.data.target_column].unique()

    # Второй проход: обучаем модель порциями.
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

    # Оцениваем на тестовой выборке.
    X_test_scaled = scaler.transform(X_test)
    predictions = classifier.predict(X_test_scaled)

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "macro_f1": f1_score(y_test, predictions, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
    }


# Измеряем обычный режим.
gc.collect()

full_metrics, full_time, full_memory = measure(run_full_mode)

# Очищаем память между измерениями.
gc.collect()

# Измеряем потоковый режим.
stream_metrics, stream_time, stream_memory = measure(run_streaming_mode)


# Вывод результатов.
print("\n" + "=" * 50)
print("СРАВНЕНИЕ РЕЖИМОВ ОБУЧЕНИЯ")
print("=" * 50)

print("\nОбычный режим:")
print(f"Время: {full_time:.6f} сек.")
print(f"Дополнительная пиковая память: {full_memory:.3f} МБ")
print(f"Accuracy: {full_metrics['accuracy']:.4f}")
print(f"Macro-F1: {full_metrics['macro_f1']:.4f}")
print(f"Balanced Accuracy: " f"{full_metrics['balanced_accuracy']:.4f}")

print("\nПотоковый режим:")
print(f"Время: {stream_time:.6f} сек.")
print(f"Дополнительная пиковая память: " f"{stream_memory:.3f} МБ")
print(f"Accuracy: {stream_metrics['accuracy']:.4f}")
print(f"Macro-F1: {stream_metrics['macro_f1']:.4f}")
print(f"Balanced Accuracy: " f"{stream_metrics['balanced_accuracy']:.4f}")

print("\nРазница во времени:")
print(f"{stream_time - full_time:.6f} сек.")

print("\nРазница в дополнительной памяти:")
print(f"{stream_memory - full_memory:.3f} МБ")

print("=" * 50)
