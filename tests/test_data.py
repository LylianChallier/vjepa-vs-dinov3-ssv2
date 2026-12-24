from pathlib import Path

import numpy as np
import pytest
import torch

from src import data
from src.data import Standardizer, inner_split, load_split
from src.encoders import ENCODERS
from src.paths import feature_path
from tests.conftest import FAKE

CPU = torch.device("cpu")
VARIANTS = ("orig", "reverse", "shuffle", "stride")
IDX = torch.tensor([7, 0, 300, 7])


@pytest.mark.parametrize("encoder", list(ENCODERS))
def test_get_shapes_and_dtype(fake_data: Path, encoder: str) -> None:
    fs = load_split(encoder, "vitb", "val", VARIANTS, CPU)
    assert len(fs) == FAKE.num_classes * FAKE.val_per_class and fs.dim == FAKE.dim
    for variant in VARIANTS:
        x = fs.get(IDX, variant)
        assert x.dtype == torch.float32
        assert x.shape == (len(IDX), fs.tokens(variant), fs.dim)
    base = 16 if ENCODERS[encoder].offline else 8
    assert [fs.tokens(v) for v in VARIANTS] == [base, base, base, base // 2]


def test_vjepa_variants_are_read_as_is(fake_data: Path) -> None:
    fs = load_split("vjepa", "vitb", "val", VARIANTS, CPU)
    keys = ["vjepa_clip", "vjepa_clip_rev", "vjepa_clip_shuf", "vjepa_clip_stride"]
    for variant, key in zip(VARIANTS, keys, strict=True):
        reference = np.load(feature_path("vitb", "val", key))[IDX.numpy()].astype(
            np.float32
        )
        assert np.array_equal(fs.get(IDX, variant).numpy(), reference)


def test_dinov3_variants_match_reference_formulas(fake_data: Path) -> None:
    fs = load_split("dinov3", "vitb", "val", ("orig",), CPU)
    x = np.load(feature_path("vitb", "val", "dinov3_frame")).astype(np.float32)
    perm = np.load(feature_path("vitb", "val", "perm"))
    rows = IDX.numpy()
    assert np.array_equal(fs.get(IDX, "reverse").numpy(), x[:, ::-1][rows])
    shuffled = x[np.arange(len(x))[:, None], perm]
    assert np.array_equal(fs.get(IDX, "shuffle").numpy(), shuffled[rows])
    assert np.array_equal(fs.get(IDX, "stride").numpy(), x[:, ::2][rows])


def test_unloaded_variant_and_grid_split_are_refused(fake_data: Path) -> None:
    fs = load_split("vjepa", "vitb", "val", ("orig",), CPU)
    with pytest.raises(ValueError, match="non chargée"):
        fs.get(IDX, "reverse")
    with pytest.raises(ValueError, match="pooled"):
        load_split("vjepa", "vitb", "grid_val", ("orig",), CPU)  # type: ignore[arg-type]


def test_chunked_loading_is_exact(
    fake_data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data, "CHUNK", 7)
    fs = load_split("dinov3", "vitb", "val", ("orig",), CPU)
    reference = np.load(feature_path("vitb", "val", "dinov3_frame"))
    everything = fs.get(torch.arange(len(fs)), "orig")
    assert np.array_equal(everything.numpy(), reference.astype(np.float32))


def test_inner_split_is_disjoint_stratified_and_stable() -> None:
    y = np.random.default_rng(0).permutation(np.repeat([0, 1, 2, 3], [100, 30, 4, 1]))
    train, held_out = inner_split(y, 0.1, seed=0)
    assert np.array_equal(np.sort(np.concatenate([train, held_out])), np.arange(len(y)))
    assert np.bincount(y[held_out], minlength=4).tolist() == [10, 3, 1, 0]
    again = inner_split(y, 0.1, seed=0)
    assert np.array_equal(train, again[0]) and np.array_equal(held_out, again[1])
    assert not np.array_equal(held_out, inner_split(y, 0.1, seed=1)[1])


def test_standardizer_uses_only_given_rows(
    fake_data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data, "CHUNK", 50)
    fs = load_split("vjepa", "vitb", "train", ("orig",), CPU)
    rows = torch.arange(0, len(fs), 3)
    std = Standardizer.fit(fs, rows)
    x = fs.get(rows, "orig")
    assert torch.allclose(std.mean, x.mean((0, 1)), atol=1e-5)
    assert torch.allclose(std.std, x.std((0, 1), correction=0), atol=1e-5)
    z = std(x)
    assert z.dtype == torch.float32
    assert torch.allclose(z.mean((0, 1)), torch.zeros(fs.dim), atol=1e-4)


def test_standardizer_constant_dimension(fake_data: Path) -> None:
    fs = load_split("dinov3", "vitb", "val", ("orig",), CPU)
    fs._arrays["orig"][..., 0] = 2.0
    z = Standardizer.fit(fs, torch.arange(len(fs)))(fs.get(IDX, "orig"))
    assert torch.isfinite(z).all() and (z[..., 0] == 0).all()
