from sklearn.metrics import accuracy_score

from src.config import load_config
from src.data import load_data, split_data, iter_batches
from src.pipeline import create_streaming_components

config = load_config()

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

scaler, classifier = create_streaming_components(config.training.random_seed)

# Первый проход: постепенно вычисляем параметры масштабирования
for X_batch, y_batch in iter_batches(X_train, y_train, config.training.chunk_size):
    scaler.partial_fit(X_batch)

# Второй проход: обучаем классификатор на пакетах
classes = sorted(y_train.unique())

for i, (X_batch, y_batch) in enumerate(
    iter_batches(X_train, y_train, config.training.chunk_size)
):
    X_scaled = scaler.transform(X_batch)

    if i == 0:
        classifier.partial_fit(X_scaled, y_batch, classes=classes)
    else:
        classifier.partial_fit(X_scaled, y_batch)

# Проверяем качество на тестовой выборке
X_test_scaled = scaler.transform(X_test)
predictions = classifier.predict(X_test_scaled)

print("Потоковая модель обучена")
print("Accuracy:", accuracy_score(y_test, predictions))
print("Предсказания:", predictions)
