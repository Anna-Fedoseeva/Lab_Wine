from sklearn.metrics import accuracy_score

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

model = create_pipeline(config.training.random_seed)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Модель обучена")
print("Accuracy:", accuracy_score(y_test, predictions))
print("Предсказания:", predictions)
