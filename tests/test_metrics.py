"""Cas calculés à la main : 5 classes, dont deux paires miroirs (0, 1) et (2, 3)."""

import json

import numpy as np
import pytest

from src.groups import ClassGroup
from src.metrics import evaluate, pair_accuracy, paired_bootstrap, partner_rate

# Partenaires temporelles croisées : 0 <-> 3 et 1 <-> 2, différentes des paires.
CROSSED = ClassGroup((0, 1, 2, 3), ((0, 1), (2, 3)), {0: 3, 3: 0, 1: 2, 2: 1})
STATIC = ClassGroup((4,), (), {})
GROUPS = {"G2": CROSSED, "G4": STATIC}

LOGITS = np.array(
    [
        # classe    0  1  2  3  4      argmax   0 contre 1 / 2 contre 3
        [5, 1, 0, 0, 0],  # y=0 :     0 juste  juste
        [5, 1, 0, 0, 0],  # y=0 :     0 juste  juste
        [2, 1, 0, 9, 0],  # y=0 :     3        juste ; partenaire temporelle
        [1, 2, 0, 0, 9],  # y=0 :     4        faux
        [5, 1, 0, 0, 0],  # y=1 :     0        faux
        [0, 0, 5, 1, 0],  # y=2 :     2 juste  juste
        [0, 9, 1, 2, 0],  # y=3 :     1        juste ; miroir de la partenaire, pas elle
        [0, 0, 0, 0, 5],  # y=4 :     4 juste
    ],
    dtype=np.float32,
)
Y = np.array([0, 0, 0, 0, 1, 2, 3, 4])


def test_evaluate_by_hand() -> None:
    result = evaluate(LOGITS, Y, GROUPS)
    assert result["top1"] == 4 / 8
    assert result["groups"] == {
        "G2": {"top1": 3 / 7, "n": 7},
        "G4": {"top1": 1.0, "n": 1},
    }
    # Paire (0, 1) déséquilibrée : rappels 3/4 et 0/1, donc 0,375 et non 3/5.
    assert result["pairs"] == {
        "G2": {"acc": (0.375 + 1.0) / 2, "per_pair": [0.375, 1.0]}
    }
    assert result["per_class"] == {"correct": [2, 0, 1, 0, 1], "count": [4, 1, 1, 1, 1]}
    json.dumps(result, allow_nan=False)


def test_partner_rate_uses_reverse_partner_not_the_pair() -> None:
    # argmax == partenaire : seulement la 3e ligne (0 -> 3).
    # within_pair : ligne 3 (9 > 2) ; aucune autre n'a logit[partenaire] > logit[y].
    rate = partner_rate(LOGITS, Y, CROSSED.reverse_partner)
    assert rate == {"argmax": 1 / 7, "within_pair": 1 / 7}
    mirror = partner_rate(LOGITS, Y, {0: 1, 1: 0, 2: 3, 3: 2})
    assert mirror == {"argmax": 1 / 7, "within_pair": 2 / 7}


def test_majority_class_predictor_is_at_chance_within_pair() -> None:
    y = np.array([0] * 90 + [1] * 10)
    logits = np.tile([1.0, 0.0], (100, 1))
    assert pair_accuracy(logits, y, [(0, 1)])["acc"] == 0.5


def test_missing_class_gives_none() -> None:
    result = evaluate(LOGITS[:4], Y[:4], GROUPS)  # seulement la classe 0
    assert result["pairs"]["G2"] == {"acc": None, "per_pair": [None, None]}
    assert result["groups"]["G4"] == {"top1": None, "n": 0}
    only_static = evaluate(LOGITS[7:], Y[7:], GROUPS)
    assert only_static["to_partner"]["G2"] == {"argmax": None, "within_pair": None}


def test_invalid_logits_are_refused() -> None:
    with pytest.raises(ValueError, match="incompatibles"):
        evaluate(LOGITS[:3], Y, GROUPS)
    broken = LOGITS.copy()
    broken[0, 0] = np.nan
    with pytest.raises(ValueError, match="non finis"):
        evaluate(broken, Y, GROUPS)


def test_paired_bootstrap_matches_direct_resampling() -> None:
    rng = np.random.default_rng(0)
    a = rng.random(400) < 0.6
    b = np.where(rng.random(400) < 0.7, a, rng.random(400) < 0.4)  # corrélé à a
    difference, low, high = paired_bootstrap(a, b, n_boot=20_000, seed=0)
    assert difference == pytest.approx(a.mean() - b.mean())
    assert low < difference < high

    gaps = a.astype(float) - b
    rows = rng.integers(0, 400, size=(20_000, 400))
    direct = np.quantile(gaps[rows].mean(1), [0.025, 0.975])
    assert [low, high] == pytest.approx(direct.tolist(), abs=0.004)


def test_paired_bootstrap_edge_cases() -> None:
    same = np.array([True, False, True])
    assert paired_bootstrap(same, same, n_boot=100, seed=0) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="appariés"):
        paired_bootstrap(same, same[:2], n_boot=100, seed=0)
