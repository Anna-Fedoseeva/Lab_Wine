from numpy.testing import assert_array_equal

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

# Первое обучение
model1 = create_pipeline(random_state=42)
model1.fit(X_train, y_train)
predictions1 = model1.predict(X_test)

# Повторное обучение с тем же seed
model2 = create_pipeline(random_state=42)
model2.fit(X_train, y_train)
predictions2 = model2.predict(X_test)

# Проверка идентичности предсказаний
assert_array_equal(predictions1, predictions2)

print("PASS: предсказания идентичны при повторном обучении.")
print("Seed:", 42)
print("Количество тестовых объектов:", len(y_test))
