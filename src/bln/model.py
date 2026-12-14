import torch
import torch.nn as nn
import torch.nn.functional as F

from .privacy import AdaptiveLearnedNoise, LearnedNoise


class ResBlock(nn.Module):
    def __init__(self, d: int, drop: float = 0.1) -> None:
        super().__init__()
        # LayerNorm preserva independência entre registros (sem mistura de batch como BatchNorm)
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.drop(F.relu(self.fc1(self.norm(x)))))


class ResNetEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, blocks: int = 3, latent: int = 16) -> None:
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden) for _ in range(blocks)])
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, latent))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.blocks(self.inp(x)))


class Adversary(nn.Module):
    def __init__(self, latent: int = 16, n_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent + n_classes, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, z: torch.Tensor, y_onehot: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, y_onehot], dim=1)).squeeze(1)


class DPALNTabular(nn.Module):
    """Encapsula encoder ResNet tabular + camada de ruído aprendível + classificador MLP."""

    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        *,
        hidden: int = 128,
        blocks: int = 3,
        latent: int = 16,
        c: float = 1.0,
        B: float | None = 4.0,
        init_sigma: float = 0.6,
        min_sigma: float = 0.25,
        max_sigma: float = 8.0,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.n_classes = n_classes
        self.latent_dim = latent
        self.B = None if B is None else float(B)

        self.encoder = ResNetEncoder(in_dim=in_dim, hidden=hidden, blocks=blocks, latent=latent)
        if B is None:
            self.noise: LearnedNoise | AdaptiveLearnedNoise = AdaptiveLearnedNoise(
                latent=latent,
                c=c,
                init_sigma=init_sigma,
                min_sigma=min_sigma,
                max_sigma=max_sigma,
            )
        else:
            self.noise = LearnedNoise(latent=latent, c=c, B=B)

        self.classifier = nn.Sequential(
            nn.Linear(latent, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, n_classes),
        )

    def effective_B(self) -> float:
        return float(self.noise.effective_B().detach().item())

    def encode(self, x: torch.Tensor, add_noise: bool = True) -> torch.Tensor:
        z_raw = self.encoder(x)
        return self.noise(z_raw, noise=add_noise)

    def forward(
        self,
        x: torch.Tensor,
        add_noise: bool = True,
        return_latents: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_raw = self.encoder(x)
        z_priv = self.noise(z_raw, noise=add_noise)
        logits = self.classifier(z_priv)
        if return_latents:
            return logits, z_raw, z_priv
        return logits
