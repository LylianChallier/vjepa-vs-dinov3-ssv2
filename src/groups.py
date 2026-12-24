"""Groupes de classes G1 à G4 : lecture et validation de configs/class_groups.yaml.

Deux partenaires distinctes pour une classe :
- `pairs` : la classe opposée, utilisée pour l'accuracy intra-paire ;
- `reverse_partner` : la classe à laquelle ressemble la vidéo inversée. C'est la même par défaut,
  mais « pousser de gauche à droite » inversé ressemble à « tirer de droite à gauche ».
"""

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.paths import splits_dir
from src.runs import REPO_DIR

CLASS_GROUPS = REPO_DIR / "configs" / "class_groups.yaml"

TemplatePair = tuple[str, str]


class GroupError(ValueError):
    """class_groups.yaml incohérent, ou incompatible avec labels.json."""


@dataclass(frozen=True)
class GroupTemplates:
    """Un groupe tel qu'écrit dans le YAML, avec des templates normalisés."""

    classes: tuple[str, ...]
    pairs: tuple[TemplatePair, ...]
    reverse_pairs: tuple[TemplatePair, ...]


@dataclass(frozen=True)
class ClassGroup:
    """Un groupe en indices de classes. Sans paires, `pairs` et `reverse_partner` sont vides."""

    classes: tuple[int, ...]
    pairs: tuple[tuple[int, int], ...]
    reverse_partner: Mapping[int, int]


def normalize_template(template: str) -> str:
    """Retire les crochets : les sources SSv2 écrivent « something » avec ou sans."""
    return template.replace("[", "").replace("]", "")


def read_labels() -> dict[int, str]:
    """labels.json : indice de classe vers template normalisé."""
    text = (splits_dir() / "labels.json").read_text(encoding="utf-8")
    return {int(k): normalize_template(v) for k, v in json.loads(text).items()}


def _duplicates(items: list[str]) -> list[str]:
    return [item for item, count in Counter(items).items() if count > 1]


def _parse_classes(node: Any, path: str) -> tuple[str, ...]:
    if not isinstance(node, list) or not all(isinstance(t, str) for t in node):
        raise GroupError(f"{path} : liste de templates attendue")
    return tuple(normalize_template(t) for t in node)


def _parse_pairs(node: Any, path: str) -> tuple[TemplatePair, ...]:
    """Liste de paires où chaque classe apparaît une fois : la relation est une involution."""
    if not isinstance(node, list):
        raise GroupError(f"{path} : liste de paires attendue")
    pairs = []
    for i, item in enumerate(node):
        members = _parse_classes(item, f"{path}[{i}]")
        if len(members) != 2:
            raise GroupError(f"{path}[{i}] : 2 templates attendus, reçu {len(members)}")
        pairs.append((members[0], members[1]))
    if repeated := _duplicates([t for pair in pairs for t in pair]):
        raise GroupError(f"{path} : classes dans plusieurs paires : {repeated}")
    return tuple(pairs)


def _parse_group(name: str, node: Any) -> GroupTemplates:
    keys = set(node) if isinstance(node, dict) else set()
    if keys == {"classes"}:
        return GroupTemplates(
            _parse_classes(node["classes"], f"{name}.classes"), (), ()
        )
    if "pairs" not in keys or keys - {"pairs", "reverse_partner"}:
        raise GroupError(
            f"{name} : attendu `classes`, ou `pairs` avec `reverse_partner` facultatif"
        )
    pairs = _parse_pairs(node["pairs"], f"{name}.pairs")
    reverse_pairs = pairs
    if "reverse_partner" in keys:
        reverse_pairs = _parse_pairs(node["reverse_partner"], f"{name}.reverse_partner")
    classes = tuple(t for pair in pairs for t in pair)
    if {t for pair in reverse_pairs for t in pair} != set(classes):
        raise GroupError(
            f"{name} : `reverse_partner` et `pairs` n'ont pas les mêmes classes"
        )
    return GroupTemplates(classes, pairs, reverse_pairs)


def read_group_templates(path: Path = CLASS_GROUPS) -> dict[str, GroupTemplates]:
    """Lit le YAML et vérifie sa cohérence interne : groupes disjoints, paires valides."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise GroupError(f"{path} : dictionnaire de groupes attendu")
    groups = {name: _parse_group(name, node) for name, node in raw.items()}
    if repeated := _duplicates([t for group in groups.values() for t in group.classes]):
        raise GroupError(f"classes présentes plusieurs fois : {repeated}")
    return groups


def load_groups(
    labels: Mapping[int, str], path: Path = CLASS_GROUPS
) -> dict[str, ClassGroup]:
    """Groupes en indices de `labels` (voir `read_labels`)."""
    index = {template: i for i, template in labels.items()}
    if len(index) != len(labels):
        raise GroupError("labels.json contient des templates en double")
    templates = read_group_templates(path)
    cited = [t for group in templates.values() for t in group.classes]
    if unknown := [t for t in cited if t not in index]:
        raise GroupError(f"templates absents de labels.json : {unknown}")
    groups = {}
    for name, group in templates.items():
        partner: dict[int, int] = {}
        for a, b in group.reverse_pairs:
            partner |= {index[a]: index[b], index[b]: index[a]}
        groups[name] = ClassGroup(
            classes=tuple(index[t] for t in group.classes),
            pairs=tuple((index[a], index[b]) for a, b in group.pairs),
            reverse_partner=partner,
        )
    return groups
