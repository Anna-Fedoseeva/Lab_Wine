from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine

from src.lab5.config import GeneratorConfig


def load_reference() -> tuple[pd.DataFrame, np.ndarray]:
    """Load the canonical sklearn Wine reference dataset."""
    bunch = load_wine(as_frame=True)
    frame = bunch.data.copy()
    frame.columns = [str(c) for c in frame.columns]
    return frame, bunch.target.to_numpy(dtype=np.int64)


def _sample_labels(
    rng: np.random.Generator, n_samples: int, proportions: list[float]
) -> np.ndarray:
    counts = np.floor(np.asarray(proportions) * n_samples).astype(int)
    counts[-1] += n_samples - int(counts.sum())
    labels = np.concatenate(
        [np.full(count, cls, dtype=np.int64) for cls, count in enumerate(counts)]
    )
    rng.shuffle(labels)
    return labels


def generate_similar(
    config: GeneratorConfig,
    reference_X: pd.DataFrame | None = None,
    reference_y: np.ndarray | None = None,
) -> pd.DataFrame:
    """Class-conditional bootstrap with small Gaussian jitter."""
    if reference_X is None or reference_y is None:
        reference_X, reference_y = load_reference()
    rng = np.random.default_rng(config.seed)
    labels = _sample_labels(rng, config.n_samples, config.class_proportions)
    values = np.empty((config.n_samples, reference_X.shape[1]), dtype=np.float64)
    source = reference_X.to_numpy(dtype=np.float64)
    y_ref = np.asarray(reference_y, dtype=np.int64)
    for cls in range(3):
        positions = np.flatnonzero(labels == cls)
        candidates = source[y_ref == cls]
        chosen = rng.integers(0, len(candidates), size=len(positions))
        sampled = candidates[chosen]
        # Noise is scaled per feature to preserve the units of Wine features.
        scale = np.maximum(source.std(axis=0, ddof=1), 1e-12)
        jitter = rng.normal(0.0, config.noise_scale, size=sampled.shape) * scale
        values[positions] = sampled + jitter
    if config.mean_shift:
        values += config.mean_shift * np.maximum(source.std(axis=0, ddof=1), 1e-12)
    labels = apply_label_flip(labels, config.label_flip_rate, rng)
    result = pd.DataFrame(values, columns=reference_X.columns)
    result["target"] = labels
    return result


def generate_random(
    config: GeneratorConfig,
    reference_X: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Independent uniform feature noise inside the observed Wine ranges."""
    if reference_X is None:
        reference_X, _ = load_reference()
    rng = np.random.default_rng(config.seed)
    source = reference_X.to_numpy(dtype=np.float64)
    low, high = source.min(axis=0), source.max(axis=0)
    values = rng.uniform(low, high, size=(config.n_samples, source.shape[1]))
    if config.mean_shift:
        values += config.mean_shift * np.maximum(source.std(axis=0, ddof=1), 1e-12)
    labels = _sample_labels(rng, config.n_samples, config.class_proportions)
    labels = apply_label_flip(labels, config.label_flip_rate, rng)
    result = pd.DataFrame(values, columns=reference_X.columns)
    result["target"] = labels
    return result


def apply_label_flip(
    labels: np.ndarray, rate: float, rng: np.random.Generator
) -> np.ndarray:
    """Flip selected labels to a different class."""
    result = np.asarray(labels, dtype=np.int64).copy()
    if rate <= 0:
        return result
    count = round(len(result) * rate)
    if count == 0:
        return result
    indices = rng.choice(len(result), size=count, replace=False)
    offsets = rng.integers(1, 3, size=count)
    result[indices] = (result[indices] + offsets) % 3
    return result


def generate(config: GeneratorConfig) -> pd.DataFrame:
    if config.mode == "similar":
        return generate_similar(config)
    if config.mode == "random":
        return generate_random(config)
    raise ValueError(f"Unsupported generator mode: {config.mode}")


def iter_csv_chunks(path: str | Path, chunk_size: int) -> Iterator[pd.DataFrame]:
    """Read generated data lazily; never materialize the complete CSV."""
    yield from pd.read_csv(path, chunksize=chunk_size)


def write_generated_chunks(
    config: GeneratorConfig, output_path: str | Path | None = None
) -> Path:
    """Generate bounded chunks and append them to CSV without holding all rows."""
    path = Path(output_path or config.output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    # Per-chunk seeds make the stream deterministic and independent of chunk size.
    for chunk_index, start in enumerate(range(0, config.n_samples, config.chunk_size)):
        chunk_n = min(config.chunk_size, config.n_samples - start)
        chunk_cfg = config.model_copy(
            update={
                "n_samples": chunk_n,
                "seed": config.seed + chunk_index,
            }
        )
        chunk = generate(chunk_cfg)
        chunk.to_csv(path, mode="a", header=(chunk_index == 0), index=False)
    return path
