from typing import get_args

import numpy as np
import pytest
import torch

from src.config import EncoderName
from src.encoders import ENCODERS
from src.permutations import apply_variant

N, T = 5, 16


@pytest.fixture
def perm() -> torch.Tensor:
    rows = [np.random.default_rng(i).permutation(T) for i in range(N)]
    return torch.from_numpy(np.stack(rows))


def test_variants_on_toy_array(perm: torch.Tensor) -> None:
    x = torch.arange(T).repeat(N, 1)  # x[n, t] = t
    assert torch.equal(apply_variant(x, "orig", perm), x)
    assert apply_variant(x, "reverse", perm)[0].tolist() == list(range(15, -1, -1))
    assert torch.equal(apply_variant(x, "shuffle", perm), perm)
    assert apply_variant(x, "stride", perm)[0].tolist() == list(range(0, 16, 2))


def test_matches_reference_numpy_formulas(perm: torch.Tensor) -> None:
    x = np.random.default_rng(0).normal(
        size=(N, T, 2, 3)
    )  # dimensions en plus : grilles
    expected = {
        "reverse": x[:, ::-1],
        "shuffle": x[np.arange(N)[:, None], perm.numpy()],
        "stride": x[:, ::2],
    }
    for variant, reference in expected.items():
        result = apply_variant(torch.from_numpy(x), variant, perm)
        assert np.array_equal(result.numpy(), reference)


def test_errors() -> None:
    x = torch.zeros(N, T)
    with pytest.raises(ValueError, match="perm"):
        apply_variant(x, "shuffle", None)
    with pytest.raises(ValueError, match="inconnue"):
        apply_variant(x, "mirror", None)  # type: ignore[arg-type]


def test_token_times() -> None:
    dinov3, vjepa = ENCODERS["dinov3"], ENCODERS["vjepa"]
    assert dinov3.times("orig").tolist() == list(range(16))
    assert dinov3.times("stride").tolist() == [2 * t for t in range(8)]
    assert vjepa.times("orig").tolist() == [2 * j + 0.5 for j in range(8)]
    assert vjepa.times("stride").tolist() == [4 * j + 1 for j in range(4)]
    for spec in (dinov3, vjepa):
        assert torch.equal(spec.times("reverse"), spec.times("orig"))
        assert torch.equal(spec.times("shuffle"), spec.times("orig"))


def test_registry_matches_config() -> None:
    assert set(ENCODERS) == set(get_args(EncoderName))
