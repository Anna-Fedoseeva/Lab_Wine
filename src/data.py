from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(
    path: str = "data/raw/wine.csv",
    target_column: str = "target",
) -> tuple[pd.DataFrame, pd.Series]:
    """Загружает датасет и отделяет целевую переменную."""
    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"Файл не найден: {file_path}")

    df = pd.read_csv(file_path)

    if target_column not in df.columns:
        raise ValueError(f"Целевой столбец '{target_column}' отсутствует в датасете")

    if df[target_column].isna().any():
        raise ValueError("В целевой переменной обнаружены пропуски")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """Разделяет данные на обучающую и тестовую выборки."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def iter_batches(
    X: pd.DataFrame,
    y: pd.Series,
    chunk_size: int,
) -> Iterator[tuple[pd.DataFrame, pd.Series]]:
    """Последовательно возвращает части обучающей выборки."""
    if chunk_size <= 0:
        raise ValueError("Размер пакета должен быть положительным")

    for start in range(0, len(X), chunk_size):
        end = start + chunk_size
        yield X.iloc[start:end], y.iloc[start:end]


import numpy as np


def get_split_indices(
    path: str,
    target_column: str = "target",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Получает индексы train/test, загружая только целевой столбец."""
    targets = pd.read_csv(path, usecols=[target_column])[target_column]

    if targets.isna().any():
        raise ValueError("В целевой переменной обнаружены пропуски")

    indices = np.arange(len(targets))

    train_indices, test_indices = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=targets,
    )

    return train_indices, test_indices


def iter_csv_train_batches(
    path: str,
    target_column: str,
    train_indices: np.ndarray,
    chunk_size: int,
) -> Iterator[tuple[pd.DataFrame, pd.Series]]:
    """Читает CSV порциями и возвращает только строки train."""
    if chunk_size <= 0:
        raise ValueError("Размер пакета должен быть положительным")

    row_offset = 0

    for chunk in pd.read_csv(path, chunksize=chunk_size):
        row_indices = np.arange(
            row_offset,
            row_offset + len(chunk),
        )
        row_offset += len(chunk)

        mask = np.isin(row_indices, train_indices)
        train_chunk = chunk.iloc[mask]

        if train_chunk.empty:
            continue

        X_batch = train_chunk.drop(columns=[target_column])
        y_batch = train_chunk[target_column]

        yield X_batch, y_batch


def load_csv_rows_by_indices(
    path: str,
    target_column: str,
    selected_indices: np.ndarray,
    chunk_size: int,
) -> tuple[pd.DataFrame, pd.Series]:
    X_parts = []
    y_parts = []

    row_offset = 0

    for chunk in pd.read_csv(path, chunksize=chunk_size):
        row_indices = np.arange(
            row_offset,
            row_offset + len(chunk),
        )
        row_offset += len(chunk)

        mask = np.isin(row_indices, selected_indices)
        selected = chunk.iloc[mask]

        if not selected.empty:
            X_parts.append(selected.drop(columns=[target_column]))
            y_parts.append(selected[target_column])

    if not X_parts:
        raise ValueError("Не найдено ни одной строки с указанными индексами")

    return (
        pd.concat(X_parts, ignore_index=True),
        pd.concat(y_parts, ignore_index=True),
    )
