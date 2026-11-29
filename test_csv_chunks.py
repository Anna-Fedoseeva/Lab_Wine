from src.config import load_config
from src.data import get_split_indices, iter_csv_train_batches

config = load_config()

train_indices, test_indices = get_split_indices(
    path=config.data.path,
    target_column=config.data.target_column,
    test_size=config.data.test_size,
    random_state=config.data.random_state,
)

total_rows = 0
batch_sizes = []

for X_batch, y_batch in iter_csv_train_batches(
    path=config.data.path,
    target_column=config.data.target_column,
    train_indices=train_indices,
    chunk_size=config.training.chunk_size,
):
    total_rows += len(X_batch)
    batch_sizes.append(len(X_batch))

print("Строк в исходном CSV:", len(train_indices) + len(test_indices))
print("Строк для обучения:", total_rows)
print("Строк для тестирования:", len(test_indices))
print("Количество непустых пакетов:", len(batch_sizes))
print("Размеры пакетов:", batch_sizes)
print("Всего признаков:", X_batch.shape[1])
