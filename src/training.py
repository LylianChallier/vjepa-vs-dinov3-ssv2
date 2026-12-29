"""Boucle d'entraînement et prédiction. Ne connaît ni les fichiers ni la tâche."""

import math
import random
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.config import OptimConfig, Variant
from src.data import FeatureSet, Standardizer

PREDICT_BATCH = 4096


class DivergenceError(RuntimeError):
    """La loss n'est plus finie."""


def seed_everything(seed: int) -> None:
    """À appeler avant de construire la tête : fixe l'initialisation et le dropout."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit(
    head: nn.Module,
    batch_fn: Callable[[Tensor], tuple[Tensor, Tensor]],
    n: int,
    times: Tensor,
    cfg: OptimConfig,
    seed: int,
) -> list[float]:
    """Entraîne `head` en place et renvoie la loss moyenne de chaque epoch.

    `batch_fn` reçoit des positions dans [0, n[ et renvoie (x [B, T, D], y [B]). `seed` fixe
    l'ordre des clips, indépendamment du reste.
    """
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    steps = cfg.epochs * math.ceil(n / cfg.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    order = torch.Generator().manual_seed(seed)
    head.train()
    losses: list[float] = []
    for epoch in range(cfg.epochs):
        # Cumul sur le device : un seul .item() par epoch, donc une seule synchronisation GPU.
        total = torch.zeros((), device=times.device)
        for idx in torch.randperm(n, generator=order).split(cfg.batch_size):
            x, y = batch_fn(idx)
            loss = F.cross_entropy(head(x, times), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.detach() * len(idx)
        losses.append(total.item() / n)
        if not math.isfinite(losses[-1]):
            raise DivergenceError(
                f"loss = {losses[-1]} à l'epoch {epoch + 1} (LR {cfg.lr})"
            )
    return losses


@torch.inference_mode()
def predict(
    head: nn.Module,
    fs: FeatureSet,
    rows: Tensor,
    variant: Variant,
    std: Standardizer,
    times: Tensor,
) -> Tensor:
    """Logits [len(rows), K] sur CPU, dans l'ordre de `rows`."""
    head.eval()
    blocks = rows.split(PREDICT_BATCH)
    return torch.cat(
        [head(std(fs.get(block, variant)), times).cpu() for block in blocks]
    )
