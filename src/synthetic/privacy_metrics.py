from dataclasses import dataclass

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True)
class SyntheticFidelityAndPrivacy:
    dcr_train_median: float
    dcr_holdout_median: float
    dcr_ratio: float
    mean_wasserstein: float


def compute_dcr_and_fidelity(
    Z_synth: np.ndarray,
    Z_train_real: np.ndarray,
    Z_holdout_real: np.ndarray,
    *,
    max_eval: int = 10_000,
    random_state: int = 42,
) -> SyntheticFidelityAndPrivacy:
    """Mede fidelidade (Wasserstein 1D média) e risco de cópia (DCR treino vs holdout)."""
    rng = np.random.default_rng(random_state)

    def _subsample(arr: np.ndarray, limit: int) -> np.ndarray:
        if len(arr) <= limit:
            return arr
        idx = rng.choice(len(arr), size=limit, replace=False)
        return arr[idx]

    n_ref = min(len(Z_train_real), len(Z_holdout_real), max_eval)
    z_tr_ref = _subsample(Z_train_real, n_ref)
    z_ho_ref = _subsample(Z_holdout_real, n_ref)
    z_syn_sub = _subsample(Z_synth, max_eval)

    nn_tr = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(z_tr_ref)
    nn_ho = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(z_ho_ref)

    d_tr, _ = nn_tr.kneighbors(z_syn_sub)
    d_ho, _ = nn_ho.kneighbors(z_syn_sub)

    dcr_tr = float(np.median(d_tr))
    dcr_ho = float(np.median(d_ho))
    dcr_ratio = float(dcr_tr / max(dcr_ho, 1e-8))

    w_dists = [
        float(wasserstein_distance(z_tr_ref[:, dim], z_syn_sub[:, dim]))
        for dim in range(z_syn_sub.shape[1])
    ]

    return SyntheticFidelityAndPrivacy(
        dcr_train_median=dcr_tr,
        dcr_holdout_median=dcr_ho,
        dcr_ratio=dcr_ratio,
        mean_wasserstein=float(np.mean(w_dists)),
    )
