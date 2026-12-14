from collections.abc import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class _MLPNet(nn.Module):
    def __init__(self, in_features: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _DNNNet(nn.Module):
    def __init__(self, in_features: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TorchClassifierWrapper:
    def __init__(
        self,
        name: str,
        model_factory: Callable[[int, int], nn.Module],
        *,
        epochs: int = 25,
        batch_size: int = 512,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        random_state: int = 42,
    ) -> None:
        self.name = name
        self.model_factory = model_factory
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.random_state = random_state
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: nn.Module | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, class_weights: np.ndarray | None = None) -> None:
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)

        num_features = X.shape[1]
        num_classes = int(np.max(y)) + 1
        self.model = self.model_factory(num_features, num_classes).to(self.device)

        weight_tensor = (
            torch.tensor(class_weights, dtype=torch.float32, device=self.device)
            if class_weights is not None
            else None
        )
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))

        dataset = TensorDataset(
            torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64)),
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
            scheduler.step()

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError(f"Modelo {self.name} ainda não foi treinado.")

        self.model.eval()
        dataset = TensorDataset(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        logits_list: list[np.ndarray] = []
        with torch.no_grad():
            for (xb,) in loader:
                logits = self.model(xb.to(self.device))
                logits_list.append(logits.cpu().numpy())

        return np.concatenate(logits_list, axis=0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.predict_logits(X)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / np.sum(exp, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_logits(X), axis=1)


def build_mlp_model(epochs: int = 25, batch_size: int = 512, random_state: int = 42) -> TorchClassifierWrapper:
    return TorchClassifierWrapper(
        name="MLP",
        model_factory=lambda in_f, n_cls: _MLPNet(in_f, n_cls),
        epochs=epochs,
        batch_size=batch_size,
        random_state=random_state,
    )


def build_dnn_model(epochs: int = 25, batch_size: int = 512, random_state: int = 42) -> TorchClassifierWrapper:
    return TorchClassifierWrapper(
        name="DNN",
        model_factory=lambda in_f, n_cls: _DNNNet(in_f, n_cls),
        epochs=epochs,
        batch_size=batch_size,
        random_state=random_state,
    )
