from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, QuantileTransformer

from lod_data import CLASS_PROFILE_LABELS, normalize_class_profile
from training import (
    BalanceConfig,
    FeatureSelectionConfig,
    balance_training_indices,
    select_features_automatically,
)
from training.preprocess import LEAKAGE_OR_TARGET_COLS, _normalize_numeric_string_artifact


@dataclass
class BLNPreparedSplit:
    X_train_bal: np.ndarray
    y_train_bal: np.ndarray
    X_mem_unique: np.ndarray
    y_mem_unique: np.ndarray
    X_holdout_eval: np.ndarray
    y_holdout_eval: np.ndarray
    X_holdout_adv: np.ndarray | None
    y_holdout_adv: np.ndarray | None
    X_test: np.ndarray
    y_test: np.ndarray
    class_names: list[str]
    feature_names: list[str]
    total_features_before_selection: int


def prepare_bln_split(
    df: pd.DataFrame,
    num_classes: int | str,
    *,
    train_ratio: float = 0.6,
    holdout_ratio: float = 0.2,
    test_ratio: float = 0.2,
    split_holdout_for_adv: bool = False,
    balance_config: BalanceConfig | None = None,
    feature_selection_config: FeatureSelectionConfig | None = None,
    random_state: int = 42,
) -> BLNPreparedSplit:
    """Prepara split congelado (treino / holdout MIA / teste) sem vazamento entre etapas."""
    if not np.isclose(train_ratio + holdout_ratio + test_ratio, 1.0):
        raise ValueError("As frações train_ratio + holdout_ratio + test_ratio devem somar 1.0.")

    profile = normalize_class_profile(num_classes)
    if "Attack_type" not in df.columns:
        raise KeyError("Coluna 'Attack_type' não encontrada no DataFrame.")

    feature_df = df.drop(columns=list(LEAKAGE_OR_TARGET_COLS), errors="ignore").copy()
    categorical_cols = feature_df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric_cols = [c for c in feature_df.columns if c not in categorical_cols]

    for col in categorical_cols:
        feature_df[col] = _normalize_numeric_string_artifact(feature_df[col])

    ordered_labels = [lbl for lbl in CLASS_PROFILE_LABELS[profile] if lbl in set(df["Attack_type"].unique())]
    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(ordered_labels, dtype=object)
    y_all = label_encoder.transform(df["Attack_type"].to_numpy())

    X_train_df, X_rest_df, y_train_raw, y_rest = train_test_split(
        feature_df,
        y_all,
        test_size=(holdout_ratio + test_ratio),
        stratify=y_all,
        random_state=random_state,
    )

    test_share_of_rest = test_ratio / (holdout_ratio + test_ratio)
    X_ho_df, X_te_df, y_ho, y_te = train_test_split(
        X_rest_df,
        y_rest,
        test_size=test_share_of_rest,
        stratify=y_rest,
        random_state=random_state,
    )

    n_quantiles = max(10, min(1000, len(X_train_df)))
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                QuantileTransformer(
                    n_quantiles=n_quantiles,
                    output_distribution="normal",
                    subsample=100_000,
                    random_state=random_state,
                ),
                numeric_cols,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )

    X_tr_enc = np.asarray(preprocessor.fit_transform(X_train_df), dtype=np.float32)
    X_ho_enc = np.asarray(preprocessor.transform(X_ho_df), dtype=np.float32)
    X_te_enc = np.asarray(preprocessor.transform(X_te_df), dtype=np.float32)

    bal_cfg = balance_config or BalanceConfig(random_state=random_state)
    bal_indices, unique_indices, _ = balance_training_indices(y_train_raw, config=bal_cfg)

    X_tr_bal = X_tr_enc[bal_indices]
    y_tr_bal = y_train_raw[bal_indices]
    X_mem_unique = X_tr_enc[unique_indices]
    y_mem_unique = y_train_raw[unique_indices]

    encoded_names = [str(name) for name in preprocessor.get_feature_names_out()]
    fs_cfg = feature_selection_config or FeatureSelectionConfig(random_state=random_state)
    fs_res = select_features_automatically(
        X_tr_bal,
        y_tr_bal,
        X_te_enc,
        encoded_names,
        config=fs_cfg,
    )

    # Aplica exatamente a mesma máscara de features selecionadas em mem_unique e holdout
    selected_idx = [encoded_names.index(name) for name in fs_res.selected_feature_names]
    X_mem_sel = X_mem_unique[:, selected_idx]
    X_ho_sel = X_ho_enc[:, selected_idx]

    if split_holdout_for_adv:
        X_ho_adv, X_ho_eval, y_ho_adv, y_ho_eval = train_test_split(
            X_ho_sel,
            y_ho,
            test_size=0.5,
            stratify=y_ho,
            random_state=random_state,
        )
    else:
        X_ho_adv, y_ho_adv = None, None
        X_ho_eval, y_ho_eval = X_ho_sel, y_ho

    return BLNPreparedSplit(
        X_train_bal=fs_res.X_train,
        y_train_bal=y_tr_bal,
        X_mem_unique=X_mem_sel,
        y_mem_unique=y_mem_unique,
        X_holdout_eval=X_ho_eval,
        y_holdout_eval=y_ho_eval,
        X_holdout_adv=X_ho_adv,
        y_holdout_adv=y_ho_adv,
        X_test=fs_res.X_test,
        y_test=y_te,
        class_names=ordered_labels,
        feature_names=fs_res.selected_feature_names,
        total_features_before_selection=fs_res.total_features_before,
    )
