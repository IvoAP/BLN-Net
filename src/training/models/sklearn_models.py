from typing import Protocol

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier


class TrainableModel(Protocol):
    name: str

    def fit(self, X: np.ndarray, y: np.ndarray, class_weights: np.ndarray | None = None) -> None: ...

    def predict(self, X: np.ndarray) -> np.ndarray: ...


class SklearnModelWrapper:
    def __init__(self, name: str, estimator: object) -> None:
        self.name = name
        self.estimator = estimator

    def fit(self, X: np.ndarray, y: np.ndarray, class_weights: np.ndarray | None = None) -> None:
        del class_weights
        self.estimator.fit(X, y)  # type: ignore[attr-defined]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.estimator.predict(X))  # type: ignore[attr-defined]


def build_dt_model(random_state: int = 42) -> SklearnModelWrapper:
    return SklearnModelWrapper(
        name="DT",
        estimator=DecisionTreeClassifier(
            random_state=random_state,
        ),
    )


def build_rf_model(random_state: int = 42) -> SklearnModelWrapper:
    return SklearnModelWrapper(
        name="RF",
        estimator=RandomForestClassifier(
            n_estimators=200,
            n_jobs=-1,
            random_state=random_state,
        ),
    )


def build_rl_model(random_state: int = 42) -> SklearnModelWrapper:
    return SklearnModelWrapper(
        name="RL",
        estimator=LogisticRegression(
            max_iter=2000,
            tol=1e-2,
            random_state=random_state,
        ),
    )


def build_knn_model() -> SklearnModelWrapper:
    return SklearnModelWrapper(
        name="KNN",
        estimator=KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            n_jobs=-1,
        ),
    )


def build_svc_model(random_state: int = 42) -> SklearnModelWrapper:
    # Nystroem + SGDClassifier(loss="hinge") aproxima kernel RBF mantendo treino em ~1-2s
    return SklearnModelWrapper(
        name="SVC",
        estimator=make_pipeline(
            Nystroem(n_components=300, random_state=random_state),
            SGDClassifier(
                loss="hinge",
                alpha=1e-4,
                max_iter=1000,
                tol=1e-3,
                n_jobs=-1,
                random_state=random_state,
            ),
        ),
    )
