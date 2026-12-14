from dataclasses import dataclass

import numpy as np
from sklearn.utils.class_weight import compute_class_weight


@dataclass(frozen=True)
class BalanceConfig:
    min_samples_per_class: int = 3_000
    max_samples_per_class: int = 20_000
    median_cap_multiplier: float = 1.5
    downsample_divisor: int = 4
    random_state: int = 42


def compute_hybrid_target_counts(
    y: np.ndarray,
    config: BalanceConfig | None = None,
) -> dict[int, int]:
    """Calcula a contagem alvo por classe combinando piso para raras e teto adaptativo para majoritárias."""
    cfg = config or BalanceConfig()
    unique_classes, counts = np.unique(y, return_counts=True)
    class_counts = {int(cls): int(cnt) for cls, cnt in zip(unique_classes, counts, strict=True)}

    median_count = int(np.median(counts))
    lower_floor = min(cfg.min_samples_per_class, cfg.max_samples_per_class)
    adaptive_cap = min(
        cfg.max_samples_per_class,
        max(int(round(median_count * cfg.median_cap_multiplier)), lower_floor),
    )

    targets: dict[int, int] = {}
    for cls, count in class_counts.items():
        if count > adaptive_cap:
            reduced = max(count // cfg.downsample_divisor, lower_floor)
            targets[cls] = min(adaptive_cap, reduced) if reduced > adaptive_cap else adaptive_cap
        elif count < lower_floor:
            targets[cls] = lower_floor
        else:
            targets[cls] = count

    return targets


def balance_training_indices(
    y: np.ndarray,
    config: BalanceConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Retorna os índices selecionados (com balanceamento) e os índices únicos reais."""
    cfg = config or BalanceConfig()
    rng = np.random.default_rng(cfg.random_state)
    targets = compute_hybrid_target_counts(y, config=cfg)

    selected_indices: list[np.ndarray] = []
    for cls, target_count in sorted(targets.items()):
        cls_indices = np.flatnonzero(y == cls)
        current_count = len(cls_indices)

        if target_count < current_count:
            chosen = rng.choice(cls_indices, size=target_count, replace=False)
        elif target_count > current_count:
            extra = rng.choice(cls_indices, size=target_count - current_count, replace=True)
            chosen = np.concatenate([cls_indices, extra])
        else:
            chosen = cls_indices

        selected_indices.append(chosen)

    merged_indices = np.concatenate(selected_indices)
    rng.shuffle(merged_indices)
    unique_indices = np.unique(merged_indices)
    return merged_indices, unique_indices, targets


def balance_training_data(
    X: np.ndarray,
    y: np.ndarray,
    config: BalanceConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Aplica undersampling nas classes muito frequentes e oversampling nas minoritárias."""
    merged_indices, _, targets = balance_training_indices(y, config=config)
    return X[merged_indices], y[merged_indices], targets


def compute_balanced_class_weights(y: np.ndarray) -> np.ndarray:
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return weights.astype(np.float32)
