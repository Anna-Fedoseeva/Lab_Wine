import threading
import time

import psutil

from src.config import load_config
from src.data import load_data, split_data, iter_batches
from src.pipeline import create_pipeline, create_streaming_components


config = load_config()

X, y = load_data(config.data.path, config.data.target_column)

X_train, X_test, y_train, y_test = split_data(
    X,
    y,
    config.data.test_size,
    config.data.random_state,
)


def measure_resources(function):
    """Измеряет время и примерный пик использования памяти."""
    process = psutil.Process()
    initial_memory = process.memory_info().rss
    peak_memory = [initial_memory]
    stop_event = threading.Event()

    def monitor():
        while not stop_event.is_set():
            current_memory = process.memory_info().rss
            peak_memory[0] = max(peak_memory[0], current_memory)
            time.sleep(0.01)

    monitor_thread = threading.Thread(target=monitor)
    monitor_thread.start()

    start_time = time.perf_counter()

    try:
        function()
    finally:
        elapsed = time.perf_counter() - start_time
        stop_event.set()
        monitor_thread.join()

    memory_used_mb = max(
        0,
        peak_memory[0] - initial_memory,
    ) / (1024**2)

    return elapsed, memory_used_mb


def train_full():
    model = create_pipeline(config.training.random_seed)
    model.fit(X_train, y_train)


def train_streaming():
    scaler, classifier = create_streaming_components(config.training.random_seed)

    # Первый проход: статистики масштабирования
    for X_batch, y_batch in iter_batches(X_train, y_train, config.training.chunk_size):
        scaler.partial_fit(X_batch)

    # Второй проход: обучение классификатора
    classes = sorted(y_train.unique())

    for i, (X_batch, y_batch) in enumerate(
        iter_batches(X_train, y_train, config.training.chunk_size)
    ):
        X_scaled = scaler.transform(X_batch)

        if i == 0:
            classifier.partial_fit(X_scaled, y_batch, classes=classes)
        else:
            classifier.partial_fit(X_scaled, y_batch)


full_time, full_memory = measure_resources(train_full)
stream_time, stream_memory = measure_resources(train_streaming)

print("\nСРАВНЕНИЕ РЕСУРСОВ")
print("-" * 50)

print("\nОбычное обучение:")
print(f"Время: {full_time:.6f} сек.")
print(f"Дополнительная пиковая память: {full_memory:.3f} МБ")

print("\nПотоковое обучение:")
print(f"Время: {stream_time:.6f} сек.")
print(f"Дополнительная пиковая память: {stream_memory:.3f} МБ")
