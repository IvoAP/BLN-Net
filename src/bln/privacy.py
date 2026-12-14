import math

import torch
import torch.nn as nn
from scipy.optimize import brentq
from scipy.stats import norm


class LearnedNoise(nn.Module):
    """z' = c*tanh(z/c) + sigma*eps, com sum_j (c_j/sigma_j)^2 = B exatamente.

    O treino decide apenas como distribuir o orçamento B entre as dimensões latentes
    via softmax; ruído zero é inviável por construção.
    """

    def __init__(self, latent: int = 16, c: float = 1.0, B: float = 4.0) -> None:
        super().__init__()
        if B <= 0:
            raise ValueError(f"O orçamento B deve ser positivo, recebido: {B}")
        if c <= 0:
            raise ValueError(f"O limite c deve ser positivo, recebido: {c}")

        self.register_buffer("c", torch.full((latent,), float(c)))
        self.B = float(B)
        self.logits = nn.Parameter(torch.zeros(latent))

    def sigma(self) -> torch.Tensor:
        probs = torch.softmax(self.logits, dim=0)
        return self.c / torch.sqrt(self.B * probs)

    def forward(self, z: torch.Tensor, noise: bool = True) -> torch.Tensor:
        zc = self.c * torch.tanh(z / self.c)
        if not noise:
            return zc
        return zc + self.sigma() * torch.randn_like(zc)

    def effective_B(self) -> torch.Tensor:
        return torch.sum((self.c / self.sigma()) ** 2)


class AdaptiveLearnedNoise(nn.Module):
    """Versão sem B fixo: aprende livremente sigma_j por dimensão latente sob controle adaptativo."""

    def __init__(
        self,
        latent: int = 16,
        c: float = 1.0,
        init_sigma: float = 0.6,
        min_sigma: float = 0.25,
        max_sigma: float = 8.0,
    ) -> None:
        super().__init__()
        if c <= 0 or min_sigma <= 0 or max_sigma <= min_sigma:
            raise ValueError("Parâmetros c, min_sigma e max_sigma inválidos.")

        self.register_buffer("c", torch.full((latent,), float(c)))
        self.min_log_sigma = math.log(float(min_sigma))
        self.max_log_sigma = math.log(float(max_sigma))
        init_val = min(max(math.log(float(init_sigma)), self.min_log_sigma), self.max_log_sigma)
        self.log_sigma = nn.Parameter(torch.full((latent,), init_val))

    def sigma(self) -> torch.Tensor:
        clamped = self.log_sigma.clamp(min=self.min_log_sigma, max=self.max_log_sigma)
        return torch.exp(clamped)

    def effective_B(self) -> torch.Tensor:
        return torch.sum((self.c / self.sigma()) ** 2)

    def forward(self, z: torch.Tensor, noise: bool = True) -> torch.Tensor:
        zc = self.c * torch.tanh(z / self.c)
        if not noise:
            return zc
        return zc + self.sigma() * torch.randn_like(zc)


def eps_from_B(B: float, delta: float = 1e-6) -> float:
    """Mecanismo gaussiano analítico (Balle & Wang, 2018) na representação latente.

    No espaço branqueado pela divisão por sigma_j, o ruído é N(0, 1) e a
    sensibilidade (substituição de um registro) é mu = 2 * sqrt(B).
    """
    if B <= 0:
        raise ValueError(f"B deve ser positivo, recebido: {B}")
    mu = 2.0 * math.sqrt(float(B))

    def objective(eps: float) -> float:
        return float(norm.cdf(-eps / mu + mu / 2.0) - math.exp(eps) * norm.cdf(-eps / mu - mu / 2.0) - delta)

    try:
        return float(brentq(objective, 1e-8, 500.0))
    except ValueError:
        return float("inf")
