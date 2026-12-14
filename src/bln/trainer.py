from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

from .model import Adversary, DPALNTabular


@dataclass(frozen=True)
class BLNTrainConfig:
    B: float | None = 4.0
    latent: int = 16
    hidden: int = 128
    blocks: int = 3
    c: float = 1.0
    epochs: int = 25
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    lam: float = 0.0
    use_class_weights: bool = False
    auto_init_sigma: float = 0.4
    auto_min_sigma: float = 0.15
    auto_max_sigma: float = 8.0
    auto_target_auc: float = 0.515
    auto_adv_weight: float = 0.15
    random_state: int = 42


def _bce_constant_target(logit: torch.Tensor, target_value: float) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logit, torch.full_like(logit, target_value))


@torch.no_grad()
def _estimate_adversary_auc(
    model: DPALNTabular,
    adv: Adversary,
    X_mem: np.ndarray,
    y_mem: np.ndarray,
    X_non: np.ndarray,
    y_non: np.ndarray,
    n_classes: int,
    device: torch.device,
    max_eval: int = 4096,
) -> float:
    model.eval()
    adv.eval()
    n = min(len(X_mem), len(X_non), max_eval)
    xm = torch.from_numpy(np.ascontiguousarray(X_mem[:n], dtype=np.float32)).to(device)
    ym = torch.from_numpy(np.ascontiguousarray(y_mem[:n], dtype=np.int64)).to(device)
    xn = torch.from_numpy(np.ascontiguousarray(X_non[:n], dtype=np.float32)).to(device)
    yn = torch.from_numpy(np.ascontiguousarray(y_non[:n], dtype=np.int64)).to(device)

    sm = torch.sigmoid(adv(model.encode(xm, add_noise=True), F.one_hot(ym, n_classes).float())).cpu().numpy()
    sn = torch.sigmoid(adv(model.encode(xn, add_noise=True), F.one_hot(yn, n_classes).float())).cpu().numpy()
    labels = np.concatenate([np.ones(n), np.zeros(n)])
    scores = np.concatenate([sm, sn])
    return float(roc_auc_score(labels, scores))


def train_bln_encoder(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_classes: int,
    config: BLNTrainConfig,
    *,
    X_adv_nonmembers: np.ndarray | None = None,
    y_adv_nonmembers: np.ndarray | None = None,
) -> DPALNTabular:
    """Treina o DPALNTabular com orçamento fixo B ou em modo automático (B=None)."""
    torch.manual_seed(config.random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.random_state)

    is_auto = config.B is None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DPALNTabular(
        in_dim=X_train.shape[1],
        n_classes=n_classes,
        hidden=config.hidden,
        blocks=config.blocks,
        latent=config.latent,
        c=config.c,
        B=config.B,
        init_sigma=config.auto_init_sigma,
        min_sigma=config.auto_min_sigma,
        max_sigma=config.auto_max_sigma,
    ).to(device)

    noise_params = list(model.noise.parameters())
    backbone_params = list(model.encoder.parameters()) + list(model.classifier.parameters())
    optimizer = AdamW(
        [
            {"params": backbone_params, "lr": config.lr},
            {"params": noise_params, "lr": config.lr * 3.0 if is_auto else config.lr},
        ],
        weight_decay=config.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, config.epochs))

    class_weights_t: torch.Tensor | None = None
    if config.use_class_weights:
        counts = np.bincount(y_train, minlength=n_classes)
        w = np.clip(counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0, 50.0)
        class_weights_t = torch.tensor(w, dtype=torch.float32, device=device)

    use_adversary = is_auto or config.lam > 0
    adv_weight = config.auto_adv_weight if (is_auto and config.lam <= 0) else config.lam
    privacy_penalty = 0.0

    adv: Adversary | None = None
    opt_adv: AdamW | None = None
    X_non_t: torch.Tensor | None = None
    y_non_t: torch.Tensor | None = None

    if use_adversary:
        if X_adv_nonmembers is None or y_adv_nonmembers is None:
            raise ValueError("X_adv_nonmembers e y_adv_nonmembers são obrigatórios no modo automático ou com lam > 0.")
        adv = Adversary(latent=config.latent, n_classes=n_classes).to(device)
        opt_adv = AdamW(adv.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        X_non_t = torch.from_numpy(np.ascontiguousarray(X_adv_nonmembers, dtype=np.float32))
        y_non_t = torch.from_numpy(np.ascontiguousarray(y_adv_nonmembers, dtype=np.int64))

    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64)),
    )
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)

    for _ in range(config.epochs):
        model.train()
        if adv is not None:
            adv.train()

        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            logits, _, z_priv = model(xb, add_noise=True, return_latents=True)
            loss = F.cross_entropy(logits, yb, weight=class_weights_t)

            if is_auto and privacy_penalty > 0:
                # Só aplica pressão de aumento de ruído enquanto o atacante MIA estiver acima do alvo
                loss = loss + privacy_penalty * (model.noise.effective_B() / float(config.latent))

            if adv is not None and opt_adv is not None and X_non_t is not None and y_non_t is not None:
                idx_non = torch.randint(0, len(X_non_t), (len(xb),))
                xo = X_non_t[idx_non].to(device)
                yo = y_non_t[idx_non].to(device)
                ym_1h = F.one_hot(yb, n_classes).float()
                yo_1h = F.one_hot(yo, n_classes).float()

                with torch.no_grad():
                    z_mem_det = model.encode(xb, add_noise=True)
                    z_non_det = model.encode(xo, add_noise=True)
                loss_adv = _bce_constant_target(adv(z_mem_det, ym_1h), 1.0) + _bce_constant_target(
                    adv(z_non_det, yo_1h), 0.0
                )
                opt_adv.zero_grad(set_to_none=True)
                loss_adv.backward()
                opt_adv.step()

                if adv_weight > 0:
                    z_non = model.encode(xo, add_noise=True)
                    adv_loss_on_enc = _bce_constant_target(adv(z_priv, ym_1h), 1.0) + _bce_constant_target(
                        adv(z_non, yo_1h), 0.0
                    )
                    loss = loss - adv_weight * torch.tanh(adv_loss_on_enc / 2.0) * 2.0

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        scheduler.step()

        if is_auto and adv is not None and X_adv_nonmembers is not None and y_adv_nonmembers is not None:
            adv_auc = _estimate_adversary_auc(
                model, adv, X_train, y_train, X_adv_nonmembers, y_adv_nonmembers, n_classes, device
            )
            if adv_auc > config.auto_target_auc:
                privacy_penalty = min(1.0, privacy_penalty * 1.5 + 0.01)
            else:
                privacy_penalty = privacy_penalty * 0.5
                if privacy_penalty < 1e-4:
                    privacy_penalty = 0.0

    model.eval()
    return model


@torch.no_grad()
def encode_latents(
    model: DPALNTabular,
    X: np.ndarray,
    *,
    add_noise: bool = True,
    batch_size: int = 2048,
) -> np.ndarray:
    """Extrai representações latentes (em lotes para suportar também o dataset DNN)."""
    model.eval()
    device = next(model.parameters()).device
    dataset = TensorDataset(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    latents: list[np.ndarray] = []
    for (xb,) in loader:
        z = model.encode(xb.to(device), add_noise=add_noise)
        latents.append(z.cpu().numpy())

    return np.concatenate(latents, axis=0).astype(np.float32)


@torch.no_grad()
def predict_bln_logits(
    model: DPALNTabular,
    X: np.ndarray,
    *,
    add_noise: bool = True,
    batch_size: int = 2048,
) -> np.ndarray:
    """Prediz logits do classificador acoplado ao BLN em lotes."""
    model.eval()
    device = next(model.parameters()).device
    dataset = TensorDataset(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    logits_list: list[np.ndarray] = []
    for (xb,) in loader:
        logits = model(xb.to(device), add_noise=add_noise, return_latents=False)
        logits_list.append(logits.cpu().numpy())  # type: ignore[union-attr]

    return np.concatenate(logits_list, axis=0)
