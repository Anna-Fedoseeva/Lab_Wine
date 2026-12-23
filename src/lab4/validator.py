from dataclasses import dataclass

import numpy as np


@dataclass
class ClassStats:
    mean: np.ndarray
    covariance_inverse: np.ndarray
    threshold: float


class WineValidator:
    """Class-conditional Mahalanobis validator + model-confidence gate."""

    def __init__(
        self,
        confidence_threshold=0.55,
        distance_percentile=99.5,
        covariance_regularization=1e-3,
    ):
        self.confidence_threshold = float(confidence_threshold)
        self.distance_percentile = float(distance_percentile)
        self.regularization = float(covariance_regularization)
        self.classes_ = None
        self.stats_ = {}
        self.n_features_ = None

    @staticmethod
    def _mahalanobis_squared(X, mean, inv_cov):
        delta = X - mean
        return np.einsum("ij,jk,ik->i", delta, inv_cov, delta)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or len(X) != len(y) or not len(X):
            raise ValueError("X must be a non-empty 2D array and y must match")
        if not np.isfinite(X).all():
            raise ValueError("Training features contain NaN/Inf")
        self.classes_ = np.unique(y)
        self.n_features_ = X.shape[1]
        self.stats_ = {}
        for cls in self.classes_:
            group = X[y == cls]
            if len(group) < 2:
                raise ValueError(f"Class {cls} needs at least two training samples")
            mean = group.mean(axis=0)
            cov = np.cov(group, rowvar=False)
            cov += np.eye(X.shape[1]) * self.regularization
            inv = np.linalg.pinv(cov)
            d2 = self._mahalanobis_squared(group, mean, inv)
            threshold = float(np.percentile(d2, self.distance_percentile))
            self.stats_[cls] = ClassStats(mean, inv, threshold)
        return self

    def fit_chunks(self, chunks_factory):
        """Fit in two passes over a re-iterable chunk source or a factory.

        The source is reopened for the threshold pass; chunks are never collected
        into a list and the complete feature matrix is never materialized.
        """
        if callable(chunks_factory):
            make_chunks = chunks_factory
        else:
            # A list/tuple is re-iterable, but a one-shot iterator is not safe for
            # the required second pass. Accept only objects whose iter() differs.
            if iter(chunks_factory) is chunks_factory:
                raise TypeError(
                    "fit_chunks requires a chunk factory or a re-iterable source"
                )

            def make_chunks():
                return iter(chunks_factory)

        per_class = {}
        n_features = None
        for Xc, yc in make_chunks():
            Xc = np.asarray(Xc, dtype=np.float64)
            yc = np.asarray(yc)
            if Xc.ndim != 2 or len(Xc) != len(yc) or len(Xc) == 0:
                raise ValueError("Invalid chunk shapes")
            if not np.isfinite(Xc).all():
                raise ValueError("Chunk contains NaN/Inf")
            if n_features is None:
                n_features = Xc.shape[1]
            elif Xc.shape[1] != n_features:
                raise ValueError("Inconsistent number of features across chunks")
            for cls in np.unique(yc):
                part = Xc[yc == cls]
                n, total, cross = len(part), part.sum(axis=0), part.T @ part
                if cls not in per_class:
                    per_class[cls] = [
                        0,
                        np.zeros(n_features),
                        np.zeros((n_features, n_features)),
                    ]
                acc = per_class[cls]
                acc[0] += n
                acc[1] += total
                acc[2] += cross
        if not per_class:
            raise ValueError("No samples provided")

        self.classes_ = np.array(sorted(per_class.keys()))
        self.n_features_ = n_features
        self.stats_ = {}
        for cls, (n, total, cross) in per_class.items():
            if n < 2:
                raise ValueError(f"Class {cls} needs at least two samples")
            mean = total / n
            cov = (cross - n * np.outer(mean, mean)) / (n - 1)
            cov += np.eye(n_features) * self.regularization
            self.stats_[cls] = ClassStats(mean, np.linalg.pinv(cov), 0.0)

        # Second disk pass: keep only one chunk of distances at a time.
        # Bounded reservoir keeps percentile estimation memory independent of
        # dataset size. For Wine (<=178 rows), all distances fit in the reservoir,
        # so the percentile is exact and matches full mode.
        reservoir_size = 4096
        reservoirs = {cls: [] for cls in self.classes_}
        seen = {cls: 0 for cls in self.classes_}
        rng = np.random.default_rng(0)
        for Xc, yc in make_chunks():
            Xc = np.asarray(Xc, dtype=np.float64)
            yc = np.asarray(yc)
            for cls in self.classes_:
                part = Xc[yc == cls]
                if len(part):
                    stats = self.stats_[cls]
                    batch_distances = self._mahalanobis_squared(
                        part, stats.mean, stats.covariance_inverse
                    )
                    reservoir = reservoirs[cls]
                    for distance in batch_distances:
                        seen[cls] += 1
                        if len(reservoir) < reservoir_size:
                            reservoir.append(float(distance))
                        else:
                            position = int(rng.integers(0, seen[cls]))
                            if position < reservoir_size:
                                reservoir[position] = float(distance)
        for cls in self.classes_:
            self.stats_[cls].threshold = float(
                np.percentile(reservoirs[cls], self.distance_percentile)
            )
        return self

    def score_samples(self, X, predicted_classes, probabilities):
        X = np.asarray(X, dtype=np.float64)
        predicted_classes = np.asarray(predicted_classes)
        probabilities = np.asarray(probabilities, dtype=np.float64)
        if X.shape[1] != self.n_features_:
            raise ValueError(f"Expected {self.n_features_} features, got {X.shape[1]}")
        if len(X) != len(predicted_classes) or probabilities.shape[0] != len(X):
            raise ValueError("Predictions/probabilities must match X")
        # Probability matrix columns are assumed aligned to self.classes_.
        confidence = probabilities.max(axis=1)
        distances = np.empty(len(X), dtype=np.float64)
        thresholds = np.empty(len(X), dtype=np.float64)
        for i, cls in enumerate(predicted_classes):
            if cls not in self.stats_:
                distances[i], thresholds[i] = np.inf, 0.0
            else:
                s = self.stats_[cls]
                distances[i] = self._mahalanobis_squared(
                    X[i : i + 1], s.mean, s.covariance_inverse
                )[0]
                thresholds[i] = s.threshold
        rejected = (confidence < self.confidence_threshold) | (distances > thresholds)
        # Higher score means more likely to be OOD.
        distance_ratio = distances / np.maximum(thresholds, 1e-12)
        ood_score = np.maximum(
            distance_ratio, self.confidence_threshold / np.maximum(confidence, 1e-12)
        )
        return {
            "rejected": rejected,
            "confidence": confidence,
            "distance": distances,
            "distance_threshold": thresholds,
            "ood_score": ood_score,
        }

    def parameters_dict(self):
        return {
            str(cls): {
                "mean": s.mean,
                "covariance_inverse": s.covariance_inverse,
                "threshold": s.threshold,
            }
            for cls, s in self.stats_.items()
        }
