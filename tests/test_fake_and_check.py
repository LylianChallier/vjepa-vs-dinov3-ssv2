from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from scripts import check_data
from scripts.make_fake_data import FakeConfig, make_fake_data
from src.paths import ENV_VAR, feature_path, split_csv
from tests.conftest import FAKE

TINY = FakeConfig(num_classes=4, num_pairs=1, dim=4, train_per_class=4, val_per_class=2)


@pytest.fixture
def tiny_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Petit arbre propre à chaque test, qui peut donc être abîmé."""
    make_fake_data(tmp_path / "ssv2", TINY)
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "ssv2"))
    return tmp_path / "ssv2"


def test_check_passes_on_fake_tree(fake_data: Path) -> None:
    assert check_data.run_checks(["vitb"], fake=True) == 0


def test_real_expectations_reject_fake_tree(tiny_tree: Path) -> None:
    assert check_data.run_checks(["vitb"], fake=False) > 0


def _edit(split: str, key: str, change: Callable[[np.ndarray], None]) -> None:
    path = feature_path("vitb", split, key)  # type: ignore[arg-type]
    array = np.load(path)
    change(array)
    np.save(path, array)


def _swap_first_rows(array: np.ndarray) -> None:
    array[[0, 1]] = array[[1, 0]]


def _put_nan(array: np.ndarray) -> None:
    array[0] = np.nan


@pytest.mark.parametrize(
    ("split", "key", "change"),
    [
        ("train", "video_id", _swap_first_rows),
        ("train", "perm", _swap_first_rows),
        ("val", "vjepa_clip", _put_nan),
        (
            "grid_val",
            "dinov3_frame",
            _swap_first_rows,
        ),  # visible par l'alignement seulement
    ],
)
def test_check_detects_corruption(
    tiny_tree: Path, split: str, key: str, change: Callable[[np.ndarray], None]
) -> None:
    _edit(split, key, change)
    assert check_data.run_checks(["vitb"], fake=True) > 0


def test_check_reports_every_problem_before_a_missing_file(
    tiny_tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _edit("val", "dinov3_frame", _put_nan)
    feature_path("vitb", "val", "vjepa_clip_rev").unlink()
    assert check_data.run_checks(["vitb"], fake=True) > 0
    output = capsys.readouterr().out
    assert "dinov3_frame : NaN ou inf" in output
    assert "vjepa_clip_rev.npy" in output


def test_fake_data_never_overwrites(tiny_tree: Path) -> None:
    before = split_csv("train").read_bytes()
    with pytest.raises(FileExistsError):
        make_fake_data(tiny_tree, TINY)
    assert split_csv("train").read_bytes() == before


def test_fake_pairs_differ_only_by_direction(fake_data: Path) -> None:
    """Même moyenne temporelle, dérives opposées : ce que les étapes 6 et 9 supposent."""
    y = np.load(feature_path("vitb", "train", "label"))
    x = np.load(feature_path("vitb", "train", "dinov3_frame")).astype(np.float32)
    means = np.stack([x[y == c].mean((0, 1)) for c in range(FAKE.num_classes)])
    drift = np.stack(
        [
            x[y == c][:, 8:].mean((0, 1)) - x[y == c][:, :8].mean((0, 1))
            for c in range(16)
        ]
    )
    drift -= drift.mean(0)  # retire la flèche du temps commune
    gap = np.linalg.norm(means[0:16:2] - means[1:16:2], axis=1)
    other = np.linalg.norm(means[0:16:2] - means[16:24], axis=1)
    assert gap.max() < 0.2 * other.min()
    cosine = (drift[::2] * drift[1::2]).sum(1) / (
        np.linalg.norm(drift[::2], axis=1) * np.linalg.norm(drift[1::2], axis=1)
    )
    assert cosine.max() < -0.9
