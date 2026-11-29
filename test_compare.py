from sklearn.dummy import DummyClassifier
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
)

from src.config import load_config
from src.data import load_data, split_data, iter_batches
from src.pipeline import create_pipeline, create_streaming_components


config = load_config()


def bootstrap_accuracy(y_true, predictions, iterations, seed=42):
    rng = np.random.default_rng(seed)
    scores = []

    y_true = np.asarray(y_true)
    predictions = np.asarray(predictions)

    for _ in range(iterations):
        indices = rng.integers(0, len(y_true), size=len(y_true))

        score = accuracy_score(
            y_true[indices],
            predictions[indices],
        )
        scores.append(score)

    lower = np.percentile(scores, 2.5)
    upper = np.percentile(scores, 97.5)

    return lower, upper


X, y = load_data(config.data.path, config.data.target_column)

X_train, X_test, y_train, y_test = split_data(
    X,
    y,
    config.data.test_size,
    config.data.random_state,
)

# 1. Обычная модель
model = create_pipeline(config.training.random_seed)
model.fit(X_train, y_train)
pred_full = model.predict(X_test)

# 2. Потоковая модель
scaler, classifier = create_streaming_components(config.training.random_seed)

for X_batch, y_batch in iter_batches(X_train, y_train, config.training.chunk_size):
    scaler.partial_fit(X_batch)

classes = sorted(y_train.unique())

for i, (X_batch, y_batch) in enumerate(
    iter_batches(X_train, y_train, config.training.chunk_size)
):
    X_scaled = scaler.transform(X_batch)

    if i == 0:
        classifier.partial_fit(X_scaled, y_batch, classes=classes)
    else:
        classifier.partial_fit(X_scaled, y_batch)

pred_stream = classifier.predict(scaler.transform(X_test))

# 3. Наивная модель
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
pred_baseline = baseline.predict(X_test)

# Сравнение и сохранение метрик
models = {
    "Обычная модель": pred_full,
    "Потоковая модель": pred_stream,
    "Наивная модель": pred_baseline,
}

results = []

print("\nСРАВНЕНИЕ МОДЕЛЕЙ")
print("-" * 75)

for name, predictions in models.items():
    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro")
    balanced_acc = balanced_accuracy_score(y_test, predictions)

    ci_low, ci_high = bootstrap_accuracy(
        y_test,
        predictions,
        config.training.bootstrap_iterations,
        config.training.random_seed,
    )

    results.append(
        {
            "model": name,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "balanced_accuracy": balanced_acc,
            "accuracy_ci_lower": ci_low,
            "accuracy_ci_upper": ci_high,
        }
    )

    print(f"\n{name}")
    print("Accuracy:", round(accuracy, 4))
    print("Macro-F1:", round(macro_f1, 4))
    print("Balanced Accuracy:", round(balanced_acc, 4))
    print(
        "95% Accuracy CI:",
        f"[{ci_low:.4f}, {ci_high:.4f}]",
    )

metrics_df = pd.DataFrame(results)
metrics_df.to_csv(
    "reports/lab2/ml_metrics.csv",
    index=False,
    encoding="utf-8-sig",
)

print("\nМетрики сохранены в reports/lab2/ml_metrics.csv")
