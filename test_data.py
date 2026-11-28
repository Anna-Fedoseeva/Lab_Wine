from src.config import load_config
from src.data import load_data, split_data, iter_batches

config = load_config()

X, y = load_data(
    path=config.data.path,
    target_column=config.data.target_column,
)

X_train, X_test, y_train, y_test = split_data(
    X,
    y,
    test_size=config.data.test_size,
    random_state=config.data.random_state,
)

print("Всего объектов:", len(X))
print("Количество признаков:", X.shape[1])
print("Классы:", sorted(y.unique()))
print("Обучающая выборка:", X_train.shape)
print("Тестовая выборка:", X_test.shape)

batches = list(iter_batches(X_train, y_train, config.training.chunk_size))

print("Количество пакетов:", len(batches))
print("Размеры первых пакетов:", [len(batch[0]) for batch in batches[:3]])
