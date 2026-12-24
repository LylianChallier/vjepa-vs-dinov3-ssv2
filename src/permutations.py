"""Variantes temporelles des features par image, identiques à celles vues par V-JEPA."""

import torch
from torch import Tensor

from src.config import Variant


def apply_variant(x: Tensor, variant: Variant, perm: Tensor | None) -> Tensor:
    """Réordonne la dimension 1 (temps) de `x` [B, T, ...] ; `perm` [B, T] sert à shuffle."""
    if variant == "orig":
        return x
    if variant == "reverse":
        return x.flip(1)
    if variant == "stride":
        return x[:, ::2]
    if variant == "shuffle":
        if perm is None:
            raise ValueError("shuffle demande la permutation `perm` des métadonnées")
        return x[torch.arange(len(x), device=x.device)[:, None], perm]
    raise ValueError(f"variante inconnue : {variant!r}")
