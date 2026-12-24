from pathlib import Path

import pytest

from scripts.make_fake_data import FakeConfig, make_fake_data
from src.paths import ENV_VAR

FAKE = FakeConfig(num_classes=24, num_pairs=8, train_per_class=40, val_per_class=20)


@pytest.fixture(scope="session")
def fake_tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Arbre factice partagé par la session : ne pas le modifier dans un test."""
    root = tmp_path_factory.mktemp("fake") / "ssv2"
    make_fake_data(root, FAKE)
    return root


@pytest.fixture
def fake_data(fake_tree: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(ENV_VAR, str(fake_tree))
    return fake_tree
