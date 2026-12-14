from collections.abc import Callable

from .sklearn_models import (
    TrainableModel,
    build_dt_model,
    build_knn_model,
    build_rf_model,
    build_rl_model,
    build_svc_model,
)
from .torch_models import build_dnn_model, build_mlp_model

AVAILABLE_MODELS: tuple[str, ...] = ("mlp", "knn", "dt", "rf", "rl", "svc", "dnn")


def create_model(
    model_name: str,
    *,
    epochs: int = 25,
    random_state: int = 42,
) -> TrainableModel:
    key = model_name.strip().lower()
    builders: dict[str, Callable[[], TrainableModel]] = {
        "mlp": lambda: build_mlp_model(epochs=epochs, random_state=random_state),
        "knn": build_knn_model,
        "dt": lambda: build_dt_model(random_state=random_state),
        "rf": lambda: build_rf_model(random_state=random_state),
        "rl": lambda: build_rl_model(random_state=random_state),
        "svc": lambda: build_svc_model(random_state=random_state),
        "dnn": lambda: build_dnn_model(epochs=epochs, random_state=random_state),
    }

    if key not in builders:
        raise ValueError(f"Modelo inválido: {model_name!r}. Escolha entre: {', '.join(AVAILABLE_MODELS)}")

    return builders[key]()


__all__ = [
    "AVAILABLE_MODELS",
    "TrainableModel",
    "build_dnn_model",
    "build_dt_model",
    "build_knn_model",
    "build_mlp_model",
    "build_rf_model",
    "build_rl_model",
    "build_svc_model",
    "create_model",
]
