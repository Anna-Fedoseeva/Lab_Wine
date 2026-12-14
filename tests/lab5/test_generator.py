import hashlib
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.lab5.config import GeneratorConfig, Lab5Config
from src.lab5.generator import (
    apply_label_flip,
    generate,
    generate_random,
    generate_similar,
    iter_csv_chunks,
    load_reference,
    write_generated_chunks,
)
from src.lab5.metrics import compare_distributions


def make_config(**overrides):
    values = {
        "mode": "similar",
        "n_samples": 300,
        "seed": 17,
        "chunk_size": 64,
        "mean_shift": 0.0,
        "class_proportions": [0.33, 0.34, 0.33],
        "label_flip_rate": 0.0,
        "output_path": "data/synthetic/test.csv",
        "noise_scale": 0.03,
        "psi_bins": 10,
    }
    values.update(overrides)
    return GeneratorConfig(**values)


def test_config_rejects_bad_variant_and_proportions():
    with pytest.raises(ValidationError):
        Lab5Config(variant="01_Iris", generator=make_config())
    with pytest.raises(ValidationError):
        make_config(class_proportions=[0.2, 0.2, 0.2])
    with pytest.raises(ValidationError):
        make_config(label_flip_rate=1.5)


def test_output_schema_and_ranges():
    reference, _ = load_reference()
    frame = generate(make_config())
    assert list(frame.columns) == list(reference.columns) + ["target"]
    assert len(frame) == 300
    assert frame["target"].isin([0, 1, 2]).all()
    for column in reference.columns:
        assert np.isfinite(frame[column]).all()


def test_seed_reproducibility():
    cfg = make_config()
    pd.testing.assert_frame_equal(generate(cfg), generate(cfg))


def test_mean_shift_changes_feature_means():
    reference, y = load_reference()
    base = generate_similar(make_config(n_samples=600, mean_shift=0), reference, y)
    shifted = generate_similar(make_config(n_samples=600, mean_shift=1.5), reference, y)
    delta = (shifted[reference.columns].mean() - base[reference.columns].mean()).abs()
    assert (delta > 0.5 * reference.std()).all()


def test_class_proportions_drift():
    frame = generate(make_config(n_samples=1000, class_proportions=[0.7, 0.2, 0.1]))
    shares = frame.target.value_counts(normalize=True).sort_index()
    assert shares.iloc[0] == pytest.approx(0.7, abs=0.002)
    assert shares.iloc[1] == pytest.approx(0.2, abs=0.002)
    assert shares.iloc[2] == pytest.approx(0.1, abs=0.002)


def test_label_flip_changes_requested_fraction():
    labels = np.zeros(1000, dtype=int)
    flipped = apply_label_flip(labels, 0.2, np.random.default_rng(4))
    assert np.count_nonzero(flipped != labels) == 200


def test_random_and_similar_are_different():
    reference, y = load_reference()
    similar = generate_similar(make_config(n_samples=500), reference, y)
    random = generate_random(make_config(mode="random", n_samples=500), reference)
    metrics = compare_distributions(reference.assign(target=y), random, bins=10)
    assert (metrics.loc[metrics.feature.isin(reference.columns), "psi"] > 0).any()
    assert not np.allclose(
        similar[reference.columns].mean(), random[reference.columns].mean()
    )


def test_random_ranges_without_shift():
    reference, _ = load_reference()
    frame = generate_random(make_config(mode="random"), reference)
    assert (frame[reference.columns].min() >= reference.min() - 1e-12).all()
    assert (frame[reference.columns].max() <= reference.max() + 1e-12).all()


def test_streaming_writer_and_chunk_reader(tmp_path):
    cfg = make_config(n_samples=137, chunk_size=32, output_path=str(tmp_path / "x.csv"))
    path = write_generated_chunks(cfg)
    first_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    write_generated_chunks(cfg)
    second_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    chunks = list(iter_csv_chunks(path, 30))
    assert first_hash == second_hash
    assert sum(map(len, chunks)) == 137
    assert max(map(len, chunks)) <= 30
    assert path.exists()


def test_empty_label_flip_is_noop():
    labels = np.array([0, 1, 2])
    result = apply_label_flip(labels, 0.0, np.random.default_rng(1))
    np.testing.assert_array_equal(result, labels)
