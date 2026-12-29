"""Le vrai configs/class_groups.yaml. Les templates sont comparés à labels.json sur la VM."""

from src.groups import read_group_templates


def test_project_groups_are_valid() -> None:
    groups = read_group_templates()
    assert list(groups) == ["G1", "G2", "G3", "G4"]
    assert groups["G1"].pairs and groups["G2"].pairs
    assert not groups["G3"].pairs and not groups["G4"].pairs


def test_pushing_reversed_is_pulling() -> None:
    partner = dict(read_group_templates()["G2"].reverse_pairs)
    push = "Pushing something from left to right"
    assert partner[push] == "Pulling something from right to left"
