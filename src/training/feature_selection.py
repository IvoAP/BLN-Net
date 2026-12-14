from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold


@dataclass(frozen=True)
class FeatureSelectionConfig:
    mode: str = "auto"
    cumulative_importance: float = 0.999
    n_estimators: int = 100
    random_state: int = 42


@dataclass
class FeatureSelectionResult:
    X_train: np.ndarray
    X_test: np.ndarray
    selected_feature_names: list[str]
    total_features_before: int
    total_features_after: int


def select_features_automatically(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: list[str],
    config: FeatureSelectionConfig | None = None,
) -> FeatureSelectionResult:
    """Seleciona features automaticamente usando apenas o treino (VarianceThreshold + RF acumulada)."""
    cfg = config or FeatureSelectionConfig()
    mode = cfg.mode.strip().lower()
    total_before = X_train.shape[1]

    vt = VarianceThreshold(0.0)
    X_tr_var = np.asarray(vt.fit_transform(X_train), dtype=np.float32)
    X_te_var = np.asarray(vt.transform(X_test), dtype=np.float32)
    vt_mask = vt.get_support()
    names_after_vt = [name for name, keep in zip(feature_names, vt_mask, strict=True) if keep]

    if mode == "none":
        return FeatureSelectionResult(
            X_train=X_tr_var,
            X_test=X_te_var,
            selected_feature_names=names_after_vt,
            total_features_before=total_before,
            total_features_after=X_tr_var.shape[1],
        )

    if mode not in ("auto", "rf_cumulative"):
        raise ValueError(f"Modo de seleção inválido: {cfg.mode!r}. Use 'auto' ou 'none'.")

    rf = RandomForestClassifier(
        n_estimators=cfg.n_estimators,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=cfg.random_state,
    )
    rf.fit(X_tr_var, y_train)
    importances = rf.feature_importances_

    order = np.argsort(importances)[::-1]
    cum_imp = np.cumsum(importances[order])
    k = int(np.searchsorted(cum_imp, cfg.cumulative_importance) + 1)
    k = max(1, min(k, len(order)))

    selected_mask = np.zeros(len(importances), dtype=bool)
    selected_mask[order[:k]] = True

    selected_names = [name for name, keep in zip(names_after_vt, selected_mask, strict=True) if keep]
    return FeatureSelectionResult(
        X_train=X_tr_var[:, selected_mask],
        X_test=X_te_var[:, selected_mask],
        selected_feature_names=selected_names,
        total_features_before=total_before,
        total_features_after=int(selected_mask.sum()),
    )
