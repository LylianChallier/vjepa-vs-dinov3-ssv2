"""Vérifie l'arbre RECVIS_DATA, en lecture seule. À lancer sur la VM avant tout run.

    uv run python -m scripts.check_data                      # données réelles
    uv run python -m scripts.check_data --fake --sizes vitb  # arbre factice

Code de sortie 1 si un problème est trouvé.
"""

import argparse
import csv
import json
import sys
from collections.abc import Iterator
from typing import Any

import numpy as np
import yaml

from src.encoders import ENCODERS, NUM_FRAMES
from src.paths import Split, feature_path, split_csv, splits_dir
from src.runs import REPO_DIR

EXPECTED_ROWS = {"train": 168_913, "val": 24_777, "grid_train": 1_740, "grid_val": 870}
EXPECTED_DIM = {"vitb": 768, "vitl": 1024}
NUM_CLASSES = 174
GRID_SHAPE = (16, 16)
SAMPLE_ROWS = 256
GRID_SAMPLE_ROWS = 16  # une ligne de grille pèse jusqu'à 6 Mo
MIN_COSINE = 0.999
CLASS_GROUPS = REPO_DIR / "configs" / "class_groups.yaml"


def normalize_template(template: str) -> str:
    return template.replace("[", "").replace("]", "")


def read_split_csv(split: Split) -> dict[str, list[str]]:
    with split_csv(split).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {key: [row[key] for row in rows] for key in rows[0]} if rows else {}


def read_labels() -> dict[int, str]:
    text = (splits_dir() / "labels.json").read_text(encoding="utf-8")
    return {int(k): normalize_template(v) for k, v in json.loads(text).items()}


def _ints(values: list[str]) -> np.ndarray:
    return np.array([int(v) for v in values], dtype=np.int64)


def _sample(count: int, size: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.sort(rng.choice(count, size=min(size, count), replace=False))


def check_csv(split: Split, fake: bool) -> Iterator[str]:
    """Effectif du CSV, et label / template cohérents avec labels.json."""
    table, labels = read_split_csv(split), read_labels()
    if not table:
        yield "CSV vide"
        return
    count = len(table["row"])
    if not fake and count != EXPECTED_ROWS[split]:
        yield f"{count} lignes au lieu de {EXPECTED_ROWS[split]}"
    if not fake and sorted(labels) != list(range(NUM_CLASSES)):
        yield f"labels.json : indices 0 à {NUM_CLASSES - 1} attendus, {len(labels)} entrées"
    if not np.array_equal(_ints(table["row"]), np.arange(count)):
        yield "la colonne row n'est pas 0, 1, 2, ..."
    pairs = zip(table["label"], table["template"], strict=True)
    if bad := sum(labels.get(int(i)) != normalize_template(t) for i, t in pairs):
        yield f"{bad} lignes dont le template ne correspond pas à labels.json"


def check_metadata(size: str, split: Split) -> Iterator[str]:
    """Métadonnées .npy alignées ligne à ligne avec le CSV."""
    table = read_split_csv(split)
    for key in ("row", "label", "video_id"):
        if not np.array_equal(
            np.load(feature_path(size, split, key)), _ints(table[key])
        ):
            yield f"{key}.npy différent du CSV"
    if not np.load(feature_path(size, split, "ok")).all():
        yield "ok.npy contient des échecs de décodage"
    perm = np.load(feature_path(size, split, "perm"))
    ids = _ints(table["video_id"])
    if perm.shape != (len(ids), NUM_FRAMES):
        yield f"perm.npy : forme {perm.shape}"
        return
    expected = np.stack([np.random.default_rng(i).permutation(NUM_FRAMES) for i in ids])
    if bad := int((perm != expected).any(1).sum()):
        yield f"perm.npy : {bad} lignes différentes de default_rng(video_id).permutation(16)"


def _feature_keys(split: Split) -> dict[str, int]:
    """Clé de fichier vers nombre de tokens temporels attendu."""
    return {
        key: len(spec.times(variant))
        for spec in ENCODERS.values()
        for variant, key in spec.files.items()
        if not (split.startswith("grid_") and spec.name == "dinov3_cls")
    }


def check_features(size: str, split: Split, fake: bool) -> Iterator[str]:
    """Forme et dtype de chaque clé, valeurs finies sur un échantillon de lignes."""
    is_grid = split.startswith("grid_")
    count = len(read_split_csv(split)["row"])
    rows = _sample(count, GRID_SAMPLE_ROWS if is_grid else SAMPLE_ROWS)
    dims = set()
    for key, tokens in _feature_keys(split).items():
        x = np.load(feature_path(size, split, key), mmap_mode="r")
        dims.add(x.shape[-1])
        expected = (count, tokens, *(GRID_SHAPE if is_grid else ()))
        if x.shape[:-1] != expected:
            yield f"{key} : forme {x.shape}, attendu {expected} + (D,)"
            continue
        if x.dtype != np.float16:
            yield f"{key} : dtype {x.dtype}, float16 attendu"
        if not np.isfinite(x[rows]).all():
            yield f"{key} : NaN ou inf"
    if len(dims) != 1 or (not fake and dims != {EXPECTED_DIM[size]}):
        yield f"dimensions D trouvées : {sorted(dims)}"


def check_grid_alignment(split: Split) -> Iterator[str]:
    """La moyenne spatiale des grilles retombe sur les features pooled du même clip."""
    full: Split = "train" if split == "grid_train" else "val"
    table, full_table = read_split_csv(split), read_split_csv(full)
    full_rows = _ints(table[f"{full}_row"])
    if not np.array_equal(
        _ints(full_table["video_id"])[full_rows], _ints(table["video_id"])
    ):
        yield f"{full}_row ne pointe pas vers le même video_id"
        return
    rows = _sample(len(full_rows), GRID_SAMPLE_ROWS)
    for key in _feature_keys(split):
        grid = np.load(feature_path("vitb", split, key), mmap_mode="r")
        pooled = np.load(feature_path("vitb", full, key), mmap_mode="r")
        a = np.stack([np.mean(grid[r], axis=(1, 2), dtype=np.float32) for r in rows])
        b = pooled[full_rows[rows]].astype(np.float32)
        norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        cosine = float(((a * b).sum(-1) / norms).min())
        if not cosine > MIN_COSINE:  # capture aussi NaN
            yield f"{key} : cosinus minimal {cosine:.5f} avec les features pooled"


def check_class_groups() -> Iterator[str]:
    """Tous les templates cités dans class_groups.yaml existent dans labels.json."""

    def strings(node: Any) -> Iterator[str]:
        if isinstance(node, str):
            yield node
        elif isinstance(node, dict | list):
            for child in node.values() if isinstance(node, dict) else node:
                yield from strings(child)

    known = set(read_labels().values())
    groups = yaml.safe_load(CLASS_GROUPS.read_text(encoding="utf-8"))
    for template in strings(groups):
        if normalize_template(template) not in known:
            yield f"template inconnu : {template!r}"


def _guarded(check: Iterator[str]) -> Iterator[str]:
    """Transforme une exception en problème, sans perdre ceux déjà trouvés."""
    try:
        yield from check
    except (OSError, KeyError, ValueError, IndexError) as error:
        yield f"{type(error).__name__} : {error}"


def run_checks(sizes: list[str], fake: bool) -> int:
    """Lance toutes les vérifications et renvoie le nombre de problèmes."""
    pooled: tuple[Split, ...] = ("train", "val")
    grids: tuple[Split, ...] = ("grid_train", "grid_val")
    checks: list[tuple[str, Iterator[str]]] = []
    for split in (*pooled, *grids):
        checks.append((f"csv {split}", check_csv(split, fake)))
        for size in ["vitb"] if split in grids else sizes:
            checks.append((f"métadonnées {size}/{split}", check_metadata(size, split)))
            checks.append(
                (f"features {size}/{split}", check_features(size, split, fake))
            )
    checks += [(f"alignement {split}", check_grid_alignment(split)) for split in grids]
    if fake:
        print("NON VÉRIFIÉ  class_groups.yaml (l'arbre factice a ses propres classes)")
    elif CLASS_GROUPS.exists():
        checks.append(("class_groups.yaml", check_class_groups()))
    else:
        print(f"NON VÉRIFIÉ  {CLASS_GROUPS.name} (fichier absent)")

    total = 0
    for name, check in checks:
        problems = list(_guarded(check))
        print(f"{'KO' if problems else 'OK'}  {name}")
        for problem in problems:
            print(f"      {problem}")
        total += len(problems)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Vérifie les données, en lecture seule."
    )
    parser.add_argument(
        "--sizes", nargs="+", choices=list(EXPECTED_DIM), default=["vitb", "vitl"]
    )
    parser.add_argument(
        "--fake", action="store_true", help="ignore D et les effectifs officiels"
    )
    args = parser.parse_args()
    problems = run_checks(args.sizes, args.fake)
    print(f"{problems} problème(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
