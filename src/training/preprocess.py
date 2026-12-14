from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, QuantileTransformer

from lod_data import CLASS_PROFILE_LABELS, normalize_class_profile

from .balancing import BalanceConfig, balance_training_data, compute_balanced_class_weights
from .feature_selection import FeatureSelectionConfig, select_features_automatically

LEAKAGE_OR_TARGET_COLS = ("Attack_type", "Attack_label")


@dataclass
class PreparedDataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    class_names: list[str]
    class_weights: np.ndarray
    train_counts_before: dict[str, int]
    train_counts_after: dict[str, int]
    test_counts: dict[str, int]
    feature_names: list[str]
    total_features_before_selection: int


def _normalize_numeric_string_artifact(series: pd.Series) -> pd.Series:
    # Unifica strings como '0.0' e '0' vindas de CSVs distintos (Normal vs Attack)
    s = series.astype(str).str.strip()
    return s.str.replace(r"^(-?\d+)\.0$", r"\1", regex=True)


def prepare_training_data(
    df: pd.DataFrame,
    num_classes: int | str,
    test_size: float = 0.2,
    balance_config: BalanceConfig | None = None,
    feature_selection_config: FeatureSelectionConfig | None = None,
    random_state: int = 42,
) -> PreparedDataset:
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

    X_train_df, X_test_df, y_train_raw, y_test = train_test_split(
        feature_df,
        y_all,
        test_size=test_size,
        stratify=y_all,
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

    X_train_encoded = np.asarray(preprocessor.fit_transform(X_train_df), dtype=np.float32)
    X_test_encoded = np.asarray(preprocessor.transform(X_test_df), dtype=np.float32)

    train_counts_before = _decode_counts(y_train_raw, ordered_labels)
    test_counts = _decode_counts(y_test, ordered_labels)

    cfg = balance_config or BalanceConfig(random_state=random_state)
    X_train_bal, y_train_bal, _ = balance_training_data(X_train_encoded, y_train_raw, config=cfg)

    train_counts_after = _decode_counts(y_train_bal, ordered_labels)
    class_weights = compute_balanced_class_weights(y_train_bal)
    encoded_feature_names = [str(name) for name in preprocessor.get_feature_names_out()]

    fs_cfg = feature_selection_config or FeatureSelectionConfig(random_state=random_state)
    fs_result = select_features_automatically(
        X_train_bal,
        y_train_bal,
        X_test_encoded,
        encoded_feature_names,
        config=fs_cfg,
    )

    return PreparedDataset(
        X_train=fs_result.X_train,
        y_train=y_train_bal,
        X_test=fs_result.X_test,
        y_test=y_test,
        class_names=ordered_labels,
        class_weights=class_weights,
        train_counts_before=train_counts_before,
        train_counts_after=train_counts_after,
        test_counts=test_counts,
        feature_names=fs_result.selected_feature_names,
        total_features_before_selection=fs_result.total_features_before,
    )


def _decode_counts(y: np.ndarray, class_names: list[str]) -> dict[str, int]:
    unique_cls, counts = np.unique(y, return_counts=True)
    return {class_names[int(cls)]: int(cnt) for cls, cnt in zip(unique_cls, counts, strict=True)}
