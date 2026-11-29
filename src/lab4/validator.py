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

    def fit_chunks(self, chunks):
        """Fit from iterable of (X_chunk, y_chunk) using sufficient moments."""
        chunks = list(
            chunks
        )  # second pass is needed for percentile distance thresholds
        per_class = {}
        n_features = None
        for Xc, yc in chunks:
            Xc = np.asarray(Xc, dtype=np.float64)
            yc = np.asarray(yc)
            if Xc.ndim != 2 or len(Xc) != len(yc):
                raise ValueError("Invalid chunk shapes")
            if not np.isfinite(Xc).all():
                raise ValueError("Chunk contains NaN/Inf")
            n_features = Xc.shape[1]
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
        # First calculate moments from streaming sufficient statistics.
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
        # Re-pass chunks to derive distance percentile thresholds, without storing all X.
        distances = {cls: [] for cls in self.classes_}
        for Xc, yc in chunks:
            Xc = np.asarray(Xc, dtype=np.float64)
            yc = np.asarray(yc)
            for cls in self.classes_:
                part = Xc[yc == cls]
                if len(part):
                    s = self.stats_[cls]
                    distances[cls].extend(
                        self._mahalanobis_squared(
                            part, s.mean, s.covariance_inverse
                        ).tolist()
                    )
        for cls in self.classes_:
            self.stats_[cls].threshold = float(
                np.percentile(distances[cls], self.distance_percentile)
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
