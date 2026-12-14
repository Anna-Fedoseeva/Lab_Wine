import numpy as np

from src.lab4.validator import WineValidator


def sample():
    rng = np.random.default_rng(7)
    X0 = rng.normal(-1, 0.3, (50, 4))
    X1 = rng.normal(1, 0.3, (50, 4))
    return np.vstack([X0, X1]), np.array([0] * 50 + [1] * 50)


def test_full_and_chunk_stats_close():
    X, y = sample()
    full = WineValidator().fit(X, y)
    chunks = [(X[:17], y[:17]), (X[17:53], y[17:53]), (X[53:], y[53:])]
    chunk = WineValidator().fit_chunks(lambda: iter(chunks))
    for cls in full.classes_:
        assert np.allclose(full.stats_[cls].mean, chunk.stats_[cls].mean, atol=1e-8)
        assert np.allclose(
            full.stats_[cls].covariance_inverse,
            chunk.stats_[cls].covariance_inverse,
            atol=1e-8,
        )
        assert np.isclose(
            full.stats_[cls].threshold, chunk.stats_[cls].threshold, atol=1e-8
        )


def test_rejects_far_points():
    X, y = sample()
    v = WineValidator().fit(X, y)
    points = np.array([[15.0, 15.0, 15.0, 15.0]])
    result = v.score_samples(points, np.array([1]), np.array([[0.01, 0.99]]))
    assert result["rejected"][0]


def test_chunk_fit_requires_reiterable_source():
    X, y = sample()
    validator = WineValidator()
    one_shot = iter([(X, y)])
    try:
        validator.fit_chunks(one_shot)
    except TypeError as exc:
        assert "chunk factory" in str(exc)
    else:
        raise AssertionError("one-shot iterator must be rejected")
