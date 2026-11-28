import numpy as np

from src.config import load_config
from src.data import load_data, split_data
from src.pipeline import create_pipeline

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

# Обучаем pipeline только на train
model = create_pipeline(random_state=42)
model.fit(X_train, y_train)

# Получаем scaler из обученного pipeline
scaler = model.named_steps["scaler"]

# Средние значения, вычисленные scaler
scaler_means = scaler.mean_

# Средние значения только обучающей выборки
train_means = X_train.mean(axis=0).values

# Проверяем совпадение
assert np.allclose(scaler_means, train_means), (
    "ОШИБКА: scaler обучался не только на train!"
)

print("PASS: утечки данных не обнаружено.")
print("Scaler обучен только на тренировочной выборке.")
print("Train:", len(X_train))
print("Test:", len(X_test))
