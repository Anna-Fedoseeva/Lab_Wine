from collections.abc import Iterator

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, IterableDataset


def split_indices(path, target, test_size, val_size, seed):
    y = pd.read_csv(path, usecols=[target])[target].to_numpy()
    indices = np.arange(len(y))
    trainval, test = train_test_split(
        indices, test_size=test_size, stratify=y, random_state=seed
    )
    train, val = train_test_split(
        trainval, test_size=val_size, stratify=y[trainval], random_state=seed
    )
    return train, val, test, y


def iter_selected_csv(
    path, target, indices, chunk_size
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    selected = set(map(int, indices))
    offset = 0
    for chunk in pd.read_csv(path, chunksize=chunk_size):
        rows = np.arange(offset, offset + len(chunk))
        mask = np.isin(rows, list(selected))
        if mask.any():
            part = chunk.loc[mask]
            yield (
                part.drop(columns=[target]).to_numpy(dtype=np.float32),
                part[target].to_numpy(dtype=np.int64),
            )
        offset += len(chunk)


def fit_scaler_streaming(path, target, train_indices, chunk_size):
    scaler = StandardScaler()
    for X, _ in iter_selected_csv(path, target, train_indices, chunk_size):
        scaler.partial_fit(X)
    return scaler


def load_selected(path, target, indices, chunk_size):
    xs, ys = [], []
    for X, y in iter_selected_csv(path, target, indices, chunk_size):
        xs.append(X)
        ys.append(y)
    if not xs:
        raise ValueError("Выбранные индексы не найдены в CSV")
    return np.concatenate(xs), np.concatenate(ys)


class FullDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


class CSVStreamingDataset(IterableDataset):
    """Итеративно читает выбранные строки из CSV, не загружая весь файл в RAM."""

    def __init__(self, path, target, indices, scaler, chunk_size):
        self.path, self.target = str(path), target
        self.indices = np.asarray(indices)
        self.scaler, self.chunk_size = scaler, chunk_size

    def __iter__(self):
        for X, y in iter_selected_csv(
            self.path, self.target, self.indices, self.chunk_size
        ):
            X = self.scaler.transform(X).astype(np.float32)
            for i in range(len(y)):
                yield torch.tensor(X[i]), torch.tensor(y[i], dtype=torch.long)
