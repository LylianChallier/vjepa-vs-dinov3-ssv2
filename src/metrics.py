"""Métriques de classification : fonctions pures sur (logits [N, K], y [N]) en NumPy.

Une métrique sans aucun clip vaut None (null en JSON), jamais 0 ni NaN.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from src.groups import ClassGroup


def _mean(values: np.ndarray) -> float | None:
    return float(values.mean()) if len(values) else None


def top1(logits: np.ndarray, y: np.ndarray) -> float | None:
    return _mean(logits.argmax(1) == y)


def group_top1(
    logits: np.ndarray, y: np.ndarray, classes: Sequence[int]
) -> dict[str, Any]:
    """Argmax sur toutes les classes, moyenne sur les clips dont le label est dans le groupe."""
    rows = np.isin(y, classes)
    return {"top1": top1(logits[rows], y[rows]), "n": int(rows.sum())}


def pair_accuracy(
    logits: np.ndarray, y: np.ndarray, pairs: Sequence[tuple[int, int]]
) -> dict[str, Any]:
    """Accuracy intra-paire : argmax restreint à deux logits, moyenne des deux rappels.

    Équilibrée par classe, donc hasard = 0,5 même si une classe domine. `acc` est la moyenne
    des paires évaluables ; une paire dont une classe n'a aucun clip vaut None.
    """
    per_pair: list[float | None] = []
    for pair in pairs:
        recalls = []
        for position, label in enumerate(pair):
            chosen = logits[y == label][:, list(pair)].argmax(1)
            recalls.append(_mean(chosen == position))
        a, b = recalls
        per_pair.append(None if a is None or b is None else (a + b) / 2)
    valid = np.array([acc for acc in per_pair if acc is not None])
    return {"acc": _mean(valid), "per_pair": per_pair}


def partner_rate(
    logits: np.ndarray, y: np.ndarray, partner: Mapping[int, int]
) -> dict[str, float | None]:
    """Part des clips prédits comme la partenaire temporelle de leur classe.

    `argmax` : prédiction parmi toutes les classes. `within_pair` : la partenaire a un logit
    plus grand que la vraie classe. À lire sur `reverse`, avec `orig` comme référence.
    """
    rows = np.isin(y, list(partner))
    logits, y = logits[rows], y[rows]
    target = np.array([partner[int(label)] for label in y], dtype=np.int64)
    index = np.arange(len(y))
    return {
        "argmax": _mean(logits.argmax(1) == target),
        "within_pair": _mean(logits[index, target] > logits[index, y]),
    }


def per_class_counts(logits: np.ndarray, y: np.ndarray) -> dict[str, list[int]]:
    num_classes = logits.shape[1]
    correct = y[logits.argmax(1) == y]
    return {
        "correct": np.bincount(correct, minlength=num_classes).tolist(),
        "count": np.bincount(y, minlength=num_classes).tolist(),
    }


def evaluate(
    logits: np.ndarray, y: np.ndarray, groups: Mapping[str, ClassGroup]
) -> dict[str, Any]:
    """Toutes les métriques d'une variante, au format `eval.variants.<variante>`."""
    if logits.ndim != 2 or len(logits) != len(y):
        raise ValueError(f"formes incompatibles : logits {logits.shape}, y {y.shape}")
    if not np.isfinite(logits).all():
        raise ValueError("logits non finis : entraînement divergent ?")
    paired = {name: group for name, group in groups.items() if group.pairs}
    return {
        "top1": top1(logits, y),
        "groups": {
            name: group_top1(logits, y, g.classes) for name, g in groups.items()
        },
        "pairs": {
            name: pair_accuracy(logits, y, g.pairs) for name, g in paired.items()
        },
        "to_partner": {
            name: partner_rate(logits, y, g.reverse_partner)
            for name, g in paired.items()
        },
        "per_class": per_class_counts(logits, y),
    }


def paired_bootstrap(
    correct_a: np.ndarray, correct_b: np.ndarray, n_boot: int, seed: int
) -> tuple[float, float, float]:
    """Écart moyen a - b sur les mêmes clips, et bornes de son intervalle à 95 %.

    Rééchantillonner les clips revient à tirer combien de fois sort chaque valeur distincte
    de l'écart : une multinomiale, sans matrice [n_boot, N].
    """
    if correct_a.shape != correct_b.shape or correct_a.ndim != 1 or len(correct_a) == 0:
        raise ValueError(
            f"vecteurs appariés attendus : {correct_a.shape}, {correct_b.shape}"
        )
    difference = correct_a.astype(np.float64) - correct_b.astype(np.float64)
    values, counts = np.unique(difference, return_counts=True)
    n = len(difference)
    draws = np.random.default_rng(seed).multinomial(n, counts / n, size=n_boot)
    low, high = np.quantile(draws @ values / n, [0.025, 0.975])
    return float(difference.mean()), float(low), float(high)
