from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from bln import DPALNTabular, predict_bln_logits


@dataclass(frozen=True)
class MIAMetrics:
    mia_auc: float
    tpr_at_1pct_fpr: float
    mia_advantage: float
    n_members: int
    n_nonmembers: int


def _log_prob_true_class_from_logits(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1))
    true_logits = shifted[np.arange(len(y)), y]
    return true_logits - log_sum_exp


def compute_loss_attack_scores(model: object, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Retorna score contínuo de pertinência (maior = maior confiança/menor perda)."""
    if isinstance(model, DPALNTabular):
        logits = predict_bln_logits(model, X, add_noise=True)
        return _log_prob_true_class_from_logits(logits, y)

    if hasattr(model, "predict_logits"):
        logits = model.predict_logits(X)  # type: ignore[attr-defined]
        return _log_prob_true_class_from_logits(logits, y)

    estimator = getattr(model, "estimator", model)
    if hasattr(estimator, "predict_proba"):
        probs = np.asarray(estimator.predict_proba(X), dtype=np.float64)
        p_true = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0)
        return np.log(p_true)

    if hasattr(estimator, "decision_function"):
        margins = np.asarray(estimator.decision_function(X), dtype=np.float64)
        if margins.ndim == 1:
            return np.where(y == 1, margins, -margins)
        return margins[np.arange(len(y)), y]

    raise TypeError(f"Modelo {type(model).__name__} não expõe logits, predict_proba ou decision_function.")


def compute_mia_metrics(member_scores: np.ndarray, nonmember_scores: np.ndarray) -> MIAMetrics:
    scores = np.concatenate([member_scores, nonmember_scores])
    labels = np.concatenate([np.ones(len(member_scores)), np.zeros(len(nonmember_scores))])

    fpr, tpr, _ = roc_curve(labels, scores)
    auc = float(roc_auc_score(labels, scores))
    tpr_1pct = float(np.interp(0.01, fpr, tpr))
    advantage = float(np.max(tpr - fpr))

    return MIAMetrics(
        mia_auc=auc,
        tpr_at_1pct_fpr=tpr_1pct,
        mia_advantage=advantage,
        n_members=len(member_scores),
        n_nonmembers=len(nonmember_scores),
    )


def sample_balanced_mia_subsets(
    X_mem: np.ndarray,
    y_mem: np.ndarray,
    X_non: np.ndarray,
    y_non: np.ndarray,
    *,
    max_samples_per_side: int | None = 30_000,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Equilibra o mesmo número de membros únicos e não-membros para avaliação justa de MIA."""
    n = min(len(X_mem), len(X_non))
    if max_samples_per_side is not None:
        n = min(n, max_samples_per_side)

    rng = np.random.default_rng(random_state)
    mem_idx = rng.choice(len(X_mem), size=n, replace=False) if len(X_mem) > n else np.arange(len(X_mem))
    non_idx = rng.choice(len(X_non), size=n, replace=False) if len(X_non) > n else np.arange(len(X_non))

    return X_mem[mem_idx], y_mem[mem_idx], X_non[non_idx], y_non[non_idx]


def evaluate_model_mia(
    model: object,
    X_mem: np.ndarray,
    y_mem: np.ndarray,
    X_non: np.ndarray,
    y_non: np.ndarray,
) -> MIAMetrics:
    mem_scores = compute_loss_attack_scores(model, X_mem, y_mem)
    non_scores = compute_loss_attack_scores(model, X_non, y_non)
    return compute_mia_metrics(mem_scores, non_scores)
