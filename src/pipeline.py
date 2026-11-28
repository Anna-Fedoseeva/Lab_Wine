from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def create_pipeline(random_state: int = 42) -> Pipeline:
    """Создаёт воспроизводимый ML-пайплайн."""

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                SGDClassifier(
                    loss="hinge",
                    max_iter=2000,
                    tol=0.001,
                    random_state=random_state,
                ),
            ),
        ]
    )


def create_streaming_components(random_state: int = 42):
    """Создаёт компоненты для обучения по пакетам."""
    scaler = StandardScaler()

    classifier = SGDClassifier(
        loss="hinge",
        max_iter=2000,
        tol=0.001,
        random_state=random_state,
    )

    return scaler, classifier
