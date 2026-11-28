import time
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
import hashlib

from src.data import (
    get_split_indices,
    load_csv_rows_by_indices,
    iter_csv_train_batches,
)
from src.pipeline import create_streaming_components

from src.config import load_config
from src.data import load_data, split_data
from src.pipeline import create_pipeline


def train_full_mode():
    config = load_config()

    mlflow.set_tracking_uri(config.mlflow.tracking_uri)
    mlflow.set_experiment(config.mlflow.experiment_name)

    # Загружаем данные
    X, y = load_data(
        config.data.path,
        config.data.target_column,
    )

    # Разделяем на обучающую и тестовую выборки
    X_train, X_test, y_train, y_test = split_data(
        X,
        y,
        config.data.test_size,
        config.data.random_state,
    )

    # Создаём модель
    model = create_pipeline(
        random_state=config.training.random_seed,
    )

    # Обучаем модель
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    training_time = time.perf_counter() - start_time

    # Вычисляем метрики
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_f1": f1_score(y_test, y_pred, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "training_time_sec": training_time,
    }

    print("\nРезультаты обычного обучения:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    # Сохраняем модель
    output_dir = Path("reports/LAB2")
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "ml_model.joblib"
    joblib.dump(model, model_path)

    # Вычисляем SHA-256 хеш модели
    sha256_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()

    print(f"SHA-256 модели: {sha256_hash}")

    # Сохраняем хеш в отдельный файл
    hash_path = output_dir / "model_hash.txt"
    hash_path.write_text(sha256_hash, encoding="utf-8")

    # Записываем результаты в MLflow
    with mlflow.start_run(run_name="full_mode"):
        mlflow.log_param("variant", config.variant)
        mlflow.log_param("model", config.model.name)
        mlflow.log_param("model_sha256", sha256_hash)
        mlflow.log_artifact(str(hash_path))
        mlflow.log_param("random_seed", config.training.random_seed)
        mlflow.log_param("chunk_size", config.training.chunk_size)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))

        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(model_path))

    # Сохраняем метрики в CSV
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(
        output_dir / "ml_metrics.csv",
        index=False,
    )

    print(f"\nМодель сохранена: {model_path}")
    print("Результаты записаны в MLflow.")

    return model, metrics


def train_streaming_mode():
    config = load_config()

    mlflow.set_tracking_uri(config.mlflow.tracking_uri)
    mlflow.set_experiment(config.mlflow.experiment_name)

    start_time = time.perf_counter()

    # Получаем индексы обучающей и тестовой выборок
    train_indices, test_indices = get_split_indices(
        config.data.path,
        config.data.target_column,
        config.data.test_size,
        config.data.random_state,
    )

    # Загружаем тестовую выборку
    X_test, y_test = load_csv_rows_by_indices(
        config.data.path,
        config.data.target_column,
        test_indices,
        config.training.chunk_size,
    )

    # Создаём scaler и классификатор
    scaler, classifier = create_streaming_components(
        random_state=config.training.random_seed,
    )

    # Первый проход: обучаем scaler частями
    for X_batch, y_batch in iter_csv_train_batches(
        config.data.path,
        config.data.target_column,
        train_indices,
        config.training.chunk_size,
    ):
        scaler.partial_fit(X_batch)

    # Получаем все возможные классы
    classes = pd.read_csv(
        config.data.path,
        usecols=[config.data.target_column],
    )[config.data.target_column].unique()

    # Второй проход: обучаем классификатор
    for X_batch, y_batch in iter_csv_train_batches(
        config.data.path,
        config.data.target_column,
        train_indices,
        config.training.chunk_size,
    ):
        X_batch_scaled = scaler.transform(X_batch)

        classifier.partial_fit(
            X_batch_scaled,
            y_batch,
            classes=classes,
        )

    # Предсказание
    X_test_scaled = scaler.transform(X_test)
    y_pred = classifier.predict(X_test_scaled)

    training_time = time.perf_counter() - start_time

    # Метрики
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_f1": f1_score(y_test, y_pred, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "training_time_sec": training_time,
    }

    print("\nРезультаты потокового обучения:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    # Сохраняем модель
    output_dir = Path("reports/LAB2")
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "ml_model_streaming.joblib"

    joblib.dump(
        {
            "scaler": scaler,
            "classifier": classifier,
        },
        model_path,
    )

    # SHA-256
    import hashlib

    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    print(f"SHA-256 потоковой модели: {model_hash}")

    # MLflow
    with mlflow.start_run(run_name="streaming_mode"):
        mlflow.log_param("variant", config.variant)
        mlflow.log_param("mode", "streaming")
        mlflow.log_param("chunk_size", config.training.chunk_size)
        mlflow.log_param("random_seed", config.training.random_seed)
        mlflow.log_param("train_size", len(train_indices))
        mlflow.log_param("test_size", len(test_indices))
        mlflow.log_param("model_sha256", model_hash)

        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(model_path))

    # Сохраняем метрики
    pd.DataFrame([metrics]).to_csv(
        output_dir / "ml_metrics_streaming.csv",
        index=False,
    )

    print(f"\nПотоковая модель сохранена: {model_path}")
    print("Результаты потокового режима записаны в MLflow.")

    return scaler, classifier, metrics


if __name__ == "__main__":
    train_full_mode()
    train_streaming_mode()
