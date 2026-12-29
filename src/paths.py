"""Chemins des données, tous relatifs à la variable d'environnement RECVIS_DATA."""

import os
from pathlib import Path
from typing import Literal

Split = Literal["train", "val", "grid_train", "grid_val"]

ENV_VAR = "RECVIS_DATA"
POOLED = "ssv2_features_pooled"
GRIDS = "ssv2_features_grids"
FAKE_MARKER = "FAKE"  # fichier posé par scripts/make_fake_data.py à la racine


def data_root() -> Path:
    value = os.environ.get(ENV_VAR)
    if not value:
        raise RuntimeError(
            f"Variable {ENV_VAR} absente. VM : export {ENV_VAR}=/mnt/data/ssv2. "
            "PC : pointer vers un arbre factice."
        )
    root = Path(value).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"{ENV_VAR}={root} n'est pas un dossier")
    return root


def is_fake_data() -> bool:
    """Vrai si l'arbre est factice : ses résultats ne doivent pas se mêler aux vrais."""
    return (data_root() / FAKE_MARKER).exists()


def splits_dir() -> Path:
    """`splits/` à la racine ou, à défaut, dans l'archive pooled."""
    root = data_root()
    candidates = [root / "splits", root / POOLED / "splits"]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError(
        f"splits/ introuvable, cherché dans {[str(p) for p in candidates]}"
    )


def split_csv(split: Split) -> Path:
    return splits_dir() / f"{split}.csv"


def features_dir(size: str, split: Split) -> Path:
    part = GRIDS if split.startswith("grid_") else POOLED
    return data_root() / part / "features" / size / split


def feature_path(size: str, split: Split, key: str) -> Path:
    return features_dir(size, split) / f"{key}.npy"
