"""Têtes de classification sur features gelées : forward(x [B, T, D], times [T]) -> [B, K].

`mean` et `attn_nopos` ignorent l'ordre des tokens ; toutes les autres y sont sensibles.
Les tailles cachées par défaut donnent environ 1 M de paramètres à chaque tête non linéaire
(D = 768, K = 174), pour comparer des têtes de même capacité.
"""

import math
from typing import Any

import torch
from torch import Tensor, nn


class FixedLengthError(ValueError):
    """La tête a été construite pour un autre nombre de tokens."""


class MeanHead(nn.Module):
    """Moyenne temporelle puis couche linéaire."""

    def __init__(self, dim: int, tokens: int, num_classes: int) -> None:
        super().__init__()
        self.out = nn.Linear(dim, num_classes)

    def forward(self, x: Tensor, times: Tensor) -> Tensor:
        return self.out(x.mean(1))


class MiddleHead(nn.Module):
    """Couche linéaire sur le token central seul : ce qu'une seule frame permet de prédire.

    N'isole une frame que pour les encodeurs par image : chaque token de `vjepa` a vu le clip.
    """

    def __init__(self, dim: int, tokens: int, num_classes: int) -> None:
        super().__init__()
        self.out = nn.Linear(dim, num_classes)

    def forward(self, x: Tensor, times: Tensor) -> Tensor:
        return self.out(x[:, x.shape[1] // 2])


class HalvesHead(nn.Module):
    """Moyennes de la première et de la seconde moitié : linéaire, sensible à l'ordre."""

    def __init__(self, dim: int, tokens: int, num_classes: int) -> None:
        super().__init__()
        self.out = nn.Linear(2 * dim, num_classes)

    def forward(self, x: Tensor, times: Tensor) -> Tensor:
        half = x.shape[1] // 2
        return self.out(torch.cat([x[:, :half].mean(1), x[:, half:].mean(1)], dim=1))


class ConcatHead(nn.Module):
    """Tokens concaténés puis couche linéaire. Un poids par position : T est fixe."""

    def __init__(self, dim: int, tokens: int, num_classes: int) -> None:
        super().__init__()
        self.tokens = tokens
        self.out = nn.Linear(tokens * dim, num_classes)

    def forward(self, x: Tensor, times: Tensor) -> Tensor:
        if x.shape[1] != self.tokens:
            raise FixedLengthError(
                f"concat construite pour T = {self.tokens}, reçu T = {x.shape[1]}"
            )
        return self.out(x.flatten(1))


class Conv1dHead(nn.Module):
    """Projection, deux convolutions temporelles résiduelles, moyenne, couche linéaire."""

    def __init__(
        self, dim: int, tokens: int, num_classes: int, hidden: int = 344
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, hidden)
        self.convs = nn.ModuleList(
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1) for _ in range(2)
        )
        self.out = nn.Linear(hidden, num_classes)

    def forward(self, x: Tensor, times: Tensor) -> Tensor:
        z = self.proj(x).transpose(1, 2)
        for conv in self.convs:
            z = z + conv(z).relu()
        return self.out(z.mean(2))


class GruHead(nn.Module):
    """GRU à une couche, dernier état caché, couche linéaire."""

    def __init__(
        self, dim: int, tokens: int, num_classes: int, hidden: int = 304
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(dim, hidden, batch_first=True)
        self.out = nn.Linear(hidden, num_classes)

    def forward(self, x: Tensor, times: Tensor) -> Tensor:
        _, last = self.gru(x)
        return self.out(last[-1])


def sinusoidal_encoding(times: Tensor, dim: int) -> Tensor:
    """Encodage sinusoïdal de positions réelles : [T] -> [T, dim], sans paramètre."""
    if dim % 2:
        raise ValueError(f"dimension paire attendue, reçu {dim}")
    exponents = torch.arange(0, dim, 2, device=times.device, dtype=torch.float32) / dim
    angles = times[:, None] * torch.exp(-math.log(10_000.0) * exponents)
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class AttentionHead(nn.Module):
    """Token requête + une couche Transformer, avec ou sans position temporelle.

    Les deux versions ont le même nombre de paramètres : leur écart isole l'effet de l'ordre.
    """

    def __init__(
        self,
        dim: int,
        tokens: int,
        num_classes: int,
        use_position: bool,
        hidden: int = 256,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.use_position = use_position
        self.proj = nn.Linear(dim, hidden)
        self.query = nn.Parameter(0.02 * torch.randn(1, 1, hidden))
        self.layer = nn.TransformerEncoderLayer(
            hidden,
            num_heads,
            4 * hidden,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, num_classes)

    def forward(self, x: Tensor, times: Tensor) -> Tensor:
        z = self.proj(x)
        if self.use_position:
            z = z + sinusoidal_encoding(times, z.shape[-1])
        z = torch.cat([self.query.expand(len(z), -1, -1), z], dim=1)
        return self.out(self.norm(self.layer(z)[:, 0]))


HEADS: dict[str, tuple[type[nn.Module], dict[str, Any]]] = {
    "mean": (MeanHead, {}),
    "middle": (MiddleHead, {}),
    "halves": (HalvesHead, {}),
    "concat": (ConcatHead, {}),
    "conv1d": (Conv1dHead, {}),
    "gru": (GruHead, {}),
    "attn_nopos": (AttentionHead, {"use_position": False}),
    "attn_pos": (AttentionHead, {"use_position": True}),
}


def build_head(
    name: str, dim: int, tokens: int, num_classes: int, **kw: Any
) -> nn.Module:
    """Construit une tête ; `tokens` est le T d'entraînement, `kw` surcharge les tailles."""
    if name not in HEADS:
        raise ValueError(f"tête inconnue : {name!r}, attendu {list(HEADS)}")
    cls, preset = HEADS[name]
    return cls(dim, tokens, num_classes, **preset, **kw)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
