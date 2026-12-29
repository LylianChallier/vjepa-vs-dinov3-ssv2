from pathlib import Path

import pytest
import yaml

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


@pytest.fixture(scope="session")
def fake_groups(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Groupes assortis à `fake_tree` : 6 paires en G1, 2 en G2, les classes sans paire en G4."""
    pairs = [
        [f"Faux geste {p} something {way}" for way in "AB"]
        for p in range(FAKE.num_pairs)
    ]
    others = [
        f"Fausse classe {c} something"
        for c in range(2 * FAKE.num_pairs, FAKE.num_classes)
    ]
    groups = {
        "G1": {"pairs": pairs[:6]},
        "G2": {"pairs": pairs[6:]},
        "G4": {"classes": others},
    }
    path = tmp_path_factory.mktemp("groups") / "class_groups.yaml"
    path.write_text(yaml.safe_dump(groups), encoding="utf-8")
    return path
