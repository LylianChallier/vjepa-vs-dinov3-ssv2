from pathlib import Path

import numpy as np
import pytest

from scripts.make_fake_data import FakeConfig, make_fake_data
from src.groups import GroupError, load_groups, read_group_templates, read_labels
from src.paths import ENV_VAR, feature_path

VALID = """
G1:
  pairs:
    - ["Opening [something]", "Closing [something]"]
G2:
  pairs:
    - ["Push right", "Push left"]
    - ["Pull right", "Pull left"]
  reverse_partner:
    - ["Push right", "Pull left"]
    - ["Push left", "Pull right"]
G4:
  classes: ["Holding [something]"]
"""
LABELS = {
    0: "Closing something",
    1: "Holding something",
    2: "Opening something",
    3: "Pull left",
    4: "Pull right",
    5: "Push left",
    6: "Push right",
    7: "Other",
}


def _write(folder: Path, text: str) -> Path:
    path = folder / "groups.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_groups_are_resolved_to_indices(tmp_path: Path) -> None:
    groups = load_groups(LABELS, _write(tmp_path, VALID))
    assert groups["G1"].pairs == ((2, 0),)
    assert groups["G1"].reverse_partner == {2: 0, 0: 2}  # la paire, par défaut
    assert groups["G2"].pairs == ((6, 5), (4, 3))
    assert groups["G2"].reverse_partner == {6: 3, 3: 6, 5: 4, 4: 5}
    assert groups["G4"].classes == (1,)
    assert groups["G4"].pairs == () and groups["G4"].reverse_partner == {}


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('"Push right", "Push left"', '"Push right", "Push down"', "mêmes classes"),
        ("Holding", "Dropping", "absents de labels.json"),
        ("Holding [something]", "Opening something", "plusieurs fois"),  # G1 et G4
        ('"Push left", "Pull right"', '"Push right", "Pull right"', "plusieurs paires"),
        ('"Opening [something]", ', "", "2 templates"),
        ("  classes:", "  members:", "attendu `classes`"),
        ('["Holding [something]"]', "Holding", "liste de templates"),
    ],
)
def test_invalid_files_are_refused(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    assert VALID.count(old) == 1
    with pytest.raises(GroupError, match=message):
        load_groups(LABELS, _write(tmp_path, VALID.replace(old, new)))


def test_ambiguous_labels_are_refused(tmp_path: Path) -> None:
    with pytest.raises(GroupError, match="double"):
        load_groups(LABELS | {8: "Other"}, _write(tmp_path, VALID))


def test_fake_data_follows_reverse_partner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dans l'arbre factice, partenaires temporelles = même apparence, dérives opposées."""
    path = _write(tmp_path, VALID)
    cfg = FakeConfig(num_classes=9, dim=16, train_per_class=30, val_per_class=2)
    make_fake_data(tmp_path / "ssv2", cfg, read_group_templates(path))
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "ssv2"))
    labels = read_labels()
    assert len(labels) == 9 and "Holding something" in labels.values()

    y = np.load(feature_path("vitb", "train", "label"))
    x = np.load(feature_path("vitb", "train", "dinov3_frame")).astype(np.float32)
    means = np.stack([x[y == c].mean((0, 1)) for c in range(9)])
    group = load_groups(labels, path)["G2"]
    for a, b in group.pairs:
        temporal = group.reverse_partner[a]
        assert temporal != b
        gap = np.linalg.norm(means[a] - means[temporal])
        assert gap < 0.3 * np.linalg.norm(means[a] - means[b])
