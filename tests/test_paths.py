from pathlib import Path

import pytest

from src import paths


def test_missing_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(paths.ENV_VAR, raising=False)
    with pytest.raises(RuntimeError, match=paths.ENV_VAR):
        paths.data_root()


def test_root_must_exist(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "absent"))
    with pytest.raises(FileNotFoundError):
        paths.data_root()


def test_splits_root_then_pooled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    with pytest.raises(FileNotFoundError, match="splits/ introuvable"):
        paths.splits_dir()
    in_archive = tmp_path / paths.POOLED / "splits"
    in_archive.mkdir(parents=True)
    assert paths.splits_dir() == in_archive
    at_root = tmp_path / "splits"
    at_root.mkdir()
    assert paths.splits_dir() == at_root


def test_feature_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    assert paths.feature_path("vitl", "train", "label") == (
        tmp_path / "ssv2_features_pooled/features/vitl/train/label.npy"
    )
    assert paths.feature_path("vitb", "grid_val", "vjepa_clip") == (
        tmp_path / "ssv2_features_grids/features/vitb/grid_val/vjepa_clip.npy"
    )
