"""Features gelées d'un split, normalisation et split interne du train."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from src.config import Variant
from src.encoders import ENCODERS, EncoderSpec
from src.paths import feature_path
from src.permutations import apply_variant

CHUNK = 8192  # lignes traitées à la fois, pour ne jamais tout caster en float32
MIN_STD = 1e-6


class FeatureSet:
    """Features d'un encodeur sur un split, gardées en float16.

    Seul endroit qui connaît la différence DINOv3 / V-JEPA : variantes calculées à la volée
    pour les encodeurs par image, lues dans leur propre fichier pour V-JEPA.
    """

    def __init__(
        self,
        spec: EncoderSpec,
        arrays: Mapping[Variant, Tensor],
        y: Tensor,
        video_id: Tensor,
        perm: Tensor,
    ) -> None:
        if "orig" not in arrays and spec.offline:
            raise ValueError(f"{spec.name} : la variante orig est nécessaire")
        for variant, x in arrays.items():
            expected = (len(y), len(spec.times(variant)))
            if tuple(x.shape[:2]) != expected:
                raise ValueError(
                    f"{spec.name}/{variant} : [N, T] = {expected} attendu, reçu {tuple(x.shape)}"
                )
        self.spec = spec
        self.y = y
        self.video_id = video_id
        self._arrays = dict(arrays)
        self._perm = perm

    def __len__(self) -> int:
        return len(self.y)

    @property
    def dim(self) -> int:
        return next(iter(self._arrays.values())).shape[-1]

    def tokens(self, variant: Variant) -> int:
        return len(self.spec.times(variant))

    def get(self, idx: Tensor, variant: Variant) -> Tensor:
        """Clips `idx` dans la variante demandée, en float32 : [B, T, D]."""
        source: Variant = "orig" if self.spec.offline else variant
        if source not in self._arrays:
            raise ValueError(f"{self.spec.name} : variante {variant!r} non chargée")
        array = self._arrays[source]
        idx = idx.to(array.device)
        x = array[idx]
        if self.spec.offline:
            x = apply_variant(x, variant, self._perm[idx])
        return x.float()


def _load_features(path: Path, device: torch.device) -> Tensor:
    """Copie un fichier float16 vers `device` par blocs, sans doublon complet en RAM."""
    source = np.load(path, mmap_mode="r")
    if source.dtype != np.float16:
        raise ValueError(f"{path} : float16 attendu, reçu {source.dtype}")
    out = torch.empty(source.shape, dtype=torch.float16, device=device)
    for start in range(0, len(source), CHUNK):
        block = np.array(
            source[start : start + CHUNK]
        )  # copie : le memmap est en lecture seule
        out[start : start + CHUNK] = torch.from_numpy(block)
    return out


def load_split(
    encoder: str,
    size: str,
    split: Literal["train", "val"],
    variants: Sequence[Variant],
    device: torch.device,
) -> FeatureSet:
    """Charge les features pooled d'un split ; n'ouvre aucun fichier d'un autre split."""
    if split not in ("train", "val"):
        raise ValueError(f"load_split ne lit que les features pooled, reçu {split!r}")
    spec = ENCODERS[encoder]
    needed: Sequence[Variant] = (
        ("orig",) if spec.offline else tuple(dict.fromkeys(variants))
    )
    arrays = {
        v: _load_features(feature_path(size, split, spec.files[v]), device)
        for v in needed
    }

    def metadata(key: str) -> Tensor:
        values = np.load(feature_path(size, split, key)).astype(np.int64)
        return torch.from_numpy(values).to(device)

    return FeatureSet(
        spec, arrays, metadata("label"), metadata("video_id"), metadata("perm")
    )


def inner_split(
    y: np.ndarray, fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Lignes (entraînement, validation) du train, stratifiées par classe et triées.

    Reproductible à version de NumPy fixée (uv.lock) : le flux de Generator peut changer sinon.
    """
    rng = np.random.default_rng(seed)
    held_out = np.zeros(len(y), dtype=bool)
    for label in np.unique(y):
        rows = np.flatnonzero(y == label)
        if len(rows) < 2:
            continue  # classe trop petite : tout reste en entraînement
        count = min(max(1, round(fraction * len(rows))), len(rows) - 1)
        held_out[rng.permutation(rows)[:count]] = True
    return np.flatnonzero(~held_out), np.flatnonzero(held_out)


@dataclass(frozen=True)
class Standardizer:
    """Centre et réduit chaque dimension avec des statistiques calculées sur (N, T)."""

    mean: Tensor  # [D]
    std: Tensor  # [D]

    @classmethod
    def fit(cls, fs: FeatureSet, rows: Tensor) -> "Standardizer":
        """Statistiques de la variante orig sur `rows` (lignes d'entraînement uniquement)."""
        if len(rows) == 0:
            raise ValueError("Standardizer.fit : aucune ligne")
        total = square = 0.0
        count = 0
        for block in rows.split(CHUNK):
            x = fs.get(block, "orig").double().flatten(0, 1)
            total = total + x.sum(0)
            square = square + x.square().sum(0)
            count += len(x)
        mean = total / count
        std = (square / count - mean.square()).clamp_min(0).sqrt()
        std = torch.where(
            std < MIN_STD, torch.ones_like(std), std
        )  # dimension constante
        return cls(mean.float(), std.float())

    def __call__(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.std
