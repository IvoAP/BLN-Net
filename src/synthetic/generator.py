from dataclasses import dataclass

import numpy as np
from sklearn.mixture import GaussianMixture


@dataclass
class FittedClassGMM:
    class_id: int
    gmm: GaussianMixture
    n_components: int
    covariance_type: str


class ConditionalGMMGenerator:
    """Ajusta um GaussianMixture condicional por classe no espaço latente privatizado do BLN."""

    def __init__(
        self,
        *,
        max_components: int = 8,
        reg_covar: float = 1e-4,
        random_state: int = 42,
    ) -> None:
        self.max_components = max_components
        self.reg_covar = reg_covar
        self.random_state = random_state
        self.class_models: dict[int, FittedClassGMM] = {}

    def fit(self, Z_train: np.ndarray, y_train: np.ndarray) -> "ConditionalGMMGenerator":
        self.class_models.clear()
        for cls_id in np.unique(y_train):
            cls_int = int(cls_id)
            Z_cls = Z_train[y_train == cls_int]
            best_gmm, best_k, best_cov = self._fit_best_gmm_for_class(Z_cls, seed=self.random_state + cls_int)
            self.class_models[cls_int] = FittedClassGMM(
                class_id=cls_int,
                gmm=best_gmm,
                n_components=best_k,
                covariance_type=best_cov,
            )
        return self

    def _fit_best_gmm_for_class(
        self,
        Z_cls: np.ndarray,
        *,
        seed: int,
    ) -> tuple[GaussianMixture, int, str]:
        n_samples = len(Z_cls)
        candidates: list[tuple[int, str]] = []

        if n_samples >= 1000:
            for k in (1, 2, 4, 6, 8):
                if k <= self.max_components and n_samples // k >= 150:
                    candidates.append((k, "full"))
        else:
            candidates.append((1, "full"))
            for k in (1, 2, 4):
                if k <= self.max_components and n_samples // k >= 30:
                    candidates.append((k, "diag"))

        if not candidates:
            candidates = [(1, "diag")]

        best_bic = float("inf")
        best_result: tuple[GaussianMixture, int, str] | None = None

        for k, cov_type in candidates:
            gmm = GaussianMixture(
                n_components=k,
                covariance_type=cov_type,
                reg_covar=self.reg_covar,
                n_init=2,
                max_iter=200,
                random_state=seed,
            )
            gmm.fit(Z_cls)
            bic = float(gmm.bic(Z_cls))
            if bic < best_bic:
                best_bic = bic
                best_result = (gmm, k, cov_type)

        assert best_result is not None
        return best_result

    def sample(
        self,
        samples_per_class: int | dict[int, int],
        *,
        shuffle: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.class_models:
            raise RuntimeError("ConditionalGMMGenerator precisa ser ajustado com .fit() antes de .sample().")

        rng = np.random.default_rng(self.random_state)
        z_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []

        for cls_id, fitted in sorted(self.class_models.items()):
            n_req = samples_per_class[cls_id] if isinstance(samples_per_class, dict) else int(samples_per_class)
            if n_req <= 0:
                continue
            Z_gen, _ = fitted.gmm.sample(n_req)
            z_parts.append(np.asarray(Z_gen, dtype=np.float32))
            y_parts.append(np.full(n_req, cls_id, dtype=np.int64))

        Z_synth = np.concatenate(z_parts, axis=0)
        y_synth = np.concatenate(y_parts, axis=0)

        if shuffle:
            perm = rng.permutation(len(y_synth))
            Z_synth = Z_synth[perm]
            y_synth = y_synth[perm]

        return Z_synth, y_synth
