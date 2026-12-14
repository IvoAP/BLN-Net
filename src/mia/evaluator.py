import time
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score

from bln import DPALNTabular, predict_bln_logits
from training import create_model

from .attacks import evaluate_model_mia


@dataclass(frozen=True)
class ParetoExperimentRow:
    dataset: str
    num_classes: int
    regime: str
    B: float | None
    eps: float | None
    latent_dim: int | None
    model: str
    balanced_accuracy: float
    f1_macro: float
    recall_macro: float
    precision_macro: float
    mia_auc: float
    tpr_at_1pct_fpr: float
    mia_advantage: float
    train_samples: int
    test_samples: int
    mia_samples_per_side: int
    train_time_s: float

    def to_dict(self) -> dict[str, str | int | float | None]:
        return asdict(self)


def _compute_utility(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float, float]:
    return (
        float(balanced_accuracy_score(y_true, y_pred)),
        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
    )


def evaluate_bln_encoder(
    bln_model: DPALNTabular,
    *,
    dataset: str,
    num_classes: int,
    regime: str = "bln",
    B: float,
    eps: float,
    latent_dim: int,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_mem: np.ndarray,
    y_mem: np.ndarray,
    X_non: np.ndarray,
    y_non: np.ndarray,
    train_samples: int,
    train_time_s: float,
) -> ParetoExperimentRow:
    y_pred = np.argmax(predict_bln_logits(bln_model, X_test, add_noise=True), axis=1)
    bal_acc, f1_macro, recall_macro, precision_macro = _compute_utility(y_test, y_pred)
    mia = evaluate_model_mia(bln_model, X_mem, y_mem, X_non, y_non)

    return ParetoExperimentRow(
        dataset=dataset,
        num_classes=num_classes,
        regime=regime,
        B=float(B),
        eps=float(eps),
        latent_dim=int(latent_dim),
        model="BLN_Encoder",
        balanced_accuracy=bal_acc,
        f1_macro=f1_macro,
        recall_macro=recall_macro,
        precision_macro=precision_macro,
        mia_auc=mia.mia_auc,
        tpr_at_1pct_fpr=mia.tpr_at_1pct_fpr,
        mia_advantage=mia.mia_advantage,
        train_samples=int(train_samples),
        test_samples=int(len(y_test)),
        mia_samples_per_side=mia.n_members,
        train_time_s=round(float(train_time_s), 3),
    )


def evaluate_downstream_models(
    model_names: list[str],
    *,
    dataset: str,
    num_classes: int,
    regime: str,
    B: float | None,
    eps: float | None,
    latent_dim: int | None,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_mem: np.ndarray,
    y_mem: np.ndarray,
    X_non: np.ndarray,
    y_non: np.ndarray,
    epochs: int = 25,
    random_state: int = 42,
) -> list[ParetoExperimentRow]:
    rows: list[ParetoExperimentRow] = []

    for model_key in model_names:
        clf = create_model(model_key, epochs=epochs, random_state=random_state)
        t0 = time.perf_counter()
        clf.fit(X_train, y_train, class_weights=None)
        train_time_s = time.perf_counter() - t0

        y_pred = clf.predict(X_test)
        bal_acc, f1_macro, recall_macro, precision_macro = _compute_utility(y_test, y_pred)
        mia = evaluate_model_mia(clf, X_mem, y_mem, X_non, y_non)

        row = ParetoExperimentRow(
            dataset=dataset,
            num_classes=num_classes,
            regime=regime,
            B=None if B is None else float(B),
            eps=None if eps is None else float(eps),
            latent_dim=latent_dim,
            model=clf.name,
            balanced_accuracy=bal_acc,
            f1_macro=f1_macro,
            recall_macro=recall_macro,
            precision_macro=precision_macro,
            mia_auc=mia.mia_auc,
            tpr_at_1pct_fpr=mia.tpr_at_1pct_fpr,
            mia_advantage=mia.mia_advantage,
            train_samples=int(len(y_train)),
            test_samples=int(len(y_test)),
            mia_samples_per_side=mia.n_members,
            train_time_s=round(float(train_time_s), 3),
        )
        rows.append(row)
        print(
            f"     {clf.name:11s} | BalAcc={bal_acc:.4f} | F1={f1_macro:.4f} | "
            f"MIA_AUC={mia.mia_auc:.4f} | TPR@1%={mia.tpr_at_1pct_fpr:.4f} ({train_time_s:.2f}s)"
        )

    return rows
