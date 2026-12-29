"""Arbre de features factices, au même format que la VM, pour les tests et le mode --debug.

    uv run python -m scripts.make_fake_data --out /tmp/fake_ssv2
    export RECVIS_DATA=/tmp/fake_ssv2

Les classes 2p et 2p + 1 forment la paire p : même apparence, direction opposée dans le temps.
Une tête qui ignore l'ordre ne peut donc pas les séparer à partir des features par image.
Si configs/class_groups.yaml existe, ces paires sont ses partenaires temporelles.
"""

import argparse
import csv
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from src.config import Variant
from src.encoders import ENCODERS, NUM_FRAMES, TUBELET
from src.groups import CLASS_GROUPS, GroupTemplates, read_group_templates
from src.paths import FAKE_MARKER, GRIDS, POOLED

GRID_SIDE = 16
# Signe du mouvement visible dans le contenu des tokens vidéo ; nul si l'ordre est mélangé.
MOTION: dict[Variant, int] = {"orig": 1, "reverse": -1, "shuffle": 0, "stride": 1}


@dataclass(frozen=True)
class FakeConfig:
    num_classes: int = 174
    num_pairs: int = 14
    dim: int = 32
    train_per_class: int = 12
    val_per_class: int = 4
    grid_train_per_class: int = 2
    grid_val_per_class: int = 1
    noise: float = 1.0
    seed: int = 0


@dataclass(frozen=True)
class Clips:
    """Métadonnées d'un split, dans l'ordre de ses lignes."""

    label: np.ndarray
    video_id: np.ndarray
    perm: np.ndarray
    n_frames: np.ndarray

    def take(self, rows: np.ndarray) -> "Clips":
        return Clips(
            self.label[rows], self.video_id[rows], self.perm[rows], self.n_frames[rows]
        )


def _templates(cfg: FakeConfig) -> list[str]:
    paired = [
        f"Faux geste {p} [something] {way}"
        for p in range(cfg.num_pairs)
        for way in ("A", "B")
    ]
    others = [
        f"Fausse classe {c} [something]" for c in range(len(paired), cfg.num_classes)
    ]
    return paired + others


def _use_groups(
    cfg: FakeConfig, groups: Mapping[str, GroupTemplates]
) -> tuple[FakeConfig, list[str]]:
    """Place les partenaires temporelles aux indices 2p et 2p + 1, puis les autres classes."""
    pairs = [pair for group in groups.values() for pair in group.reverse_pairs]
    unpaired = [
        t for group in groups.values() if not group.pairs for t in group.classes
    ]
    cited = [t for pair in pairs for t in pair] + unpaired
    if len(cited) > cfg.num_classes:
        raise ValueError(
            f"{len(cited)} classes citées pour num_classes={cfg.num_classes}"
        )
    others = [f"Fausse classe {c}" for c in range(len(cited), cfg.num_classes)]
    return replace(cfg, num_pairs=len(pairs)), cited + others


def _directions(cfg: FakeConfig) -> np.ndarray:
    """+1 / -1 selon le membre de la paire, 0 hors paire : [num_classes]."""
    sign = np.zeros(cfg.num_classes)
    sign[0 : 2 * cfg.num_pairs : 2] = 1
    sign[1 : 2 * cfg.num_pairs : 2] = -1
    return sign


def _class_vectors(cfg: FakeConfig, rng: np.random.Generator) -> np.ndarray:
    """Un vecteur par classe, partagé par les deux membres d'une paire : [num_classes, D]."""
    vectors = rng.normal(size=(cfg.num_classes, cfg.dim))
    vectors[1 : 2 * cfg.num_pairs : 2] = vectors[0 : 2 * cfg.num_pairs : 2]
    return vectors


def _make_clips(
    cfg: FakeConfig, per_class: int, first_id: int, rng: np.random.Generator
) -> Clips:
    label = rng.permutation(np.repeat(np.arange(cfg.num_classes), per_class))
    video_id = first_id + rng.permutation(len(label))
    perm = np.stack(
        [np.random.default_rng(v).permutation(NUM_FRAMES) for v in video_id]
    )
    return Clips(label, video_id, perm, n_frames=rng.integers(12, 80, size=len(label)))


def _frame_features(
    cfg: FakeConfig,
    clips: Clips,
    class_rng: np.random.Generator,
    noise_rng: np.random.Generator,
) -> np.ndarray:
    """Features par image : apparence + dérive propre à la classe + flèche du temps commune."""
    base, drift = _class_vectors(cfg, class_rng), _class_vectors(cfg, class_rng)
    arrow = class_rng.normal(size=cfg.dim)
    ramp = np.linspace(-1, 1, NUM_FRAMES)[None, :, None]
    sign = _directions(cfg)[clips.label][:, None, None]
    y = clips.label
    noise = cfg.noise * noise_rng.normal(size=(len(y), NUM_FRAMES, cfg.dim))
    return (
        base[y][:, None] + sign * ramp * drift[y][:, None] + 0.5 * ramp * arrow + noise
    )


def _video_features(
    cfg: FakeConfig, clips: Clips, frames: np.ndarray, class_rng: np.random.Generator
) -> dict[Variant, np.ndarray]:
    """Features par tubelet : la direction du mouvement est aussi écrite dans chaque token."""
    motion, arrow = _class_vectors(cfg, class_rng), class_rng.normal(size=cfg.dim)
    sign = _directions(cfg)[clips.label][:, None]
    content = (sign * motion[clips.label] + 0.5 * arrow)[:, None]
    ordered: dict[Variant, np.ndarray] = {
        "orig": frames,
        "reverse": frames[:, ::-1],
        "shuffle": frames[np.arange(len(frames))[:, None], clips.perm],
        "stride": frames[:, ::2],
    }
    return {
        v: x.reshape(len(x), -1, TUBELET, cfg.dim).mean(2) + MOTION[v] * content
        for v, x in ordered.items()
    }


def _all_features(
    cfg: FakeConfig, clips: Clips, split_seed: int
) -> dict[str, np.ndarray]:
    """Toutes les clés pooled. Les vecteurs de classe sont communs au train et à la val."""
    features: dict[str, np.ndarray] = {}
    frames = np.empty(0)
    for i, spec in enumerate(s for s in ENCODERS.values() if s.offline):
        class_rng = np.random.default_rng([cfg.seed, 1, i])
        noise_rng = np.random.default_rng([cfg.seed, 2, i, split_seed])
        frames = _frame_features(cfg, clips, class_rng, noise_rng)
        features[spec.files["orig"]] = frames
    # Dernier encodeur par image : vjepa_img, mêmes frames que la branche vidéo.
    videos = _video_features(cfg, clips, frames, np.random.default_rng([cfg.seed, 3]))
    for variant, x in videos.items():
        features[ENCODERS["vjepa"].files[variant]] = x
    return {key: x.astype(np.float16) for key, x in features.items()}


def _to_grid(pooled: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """[N, T, D] vers [N, T, 16, 16, D], avec un décalage par quadrant de moyenne nulle."""
    half = GRID_SIDE // 2
    patches = offsets.repeat(half, axis=0).repeat(half, axis=1)
    grid = pooled[:, :, None, None].astype(np.float32) + patches.astype(np.float32)
    return grid.astype(np.float16)


def _write_split(
    folder: Path,
    csv_path: Path,
    clips: Clips,
    templates: list[str],
    features: dict[str, np.ndarray],
    extra: dict[str, np.ndarray] | None = None,
) -> None:
    folder.mkdir(parents=True)
    count = len(clips.label)
    steps = np.linspace(0, 1, NUM_FRAMES)[None] * (clips.n_frames[:, None] - 1)
    metadata = {
        "label": clips.label,
        "video_id": clips.video_id,
        "perm": clips.perm,
        "frame_idx": np.round(steps).astype(int),
        "n_frames": clips.n_frames,
        "row": np.arange(count),
        "ok": np.ones(count, dtype=bool),
    }
    for key, array in (metadata | features).items():
        np.save(folder / f"{key}.npy", array)

    extra = extra or {}
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["row", "video_id", "label", "template", "placeholders", *extra]
        )
        for i in range(count):
            label = int(clips.label[i])
            values = [int(column[i]) for column in extra.values()]
            writer.writerow(
                [i, int(clips.video_id[i]), label, templates[label], "objet", *values]
            )


def _pick_grid_rows(
    clips: Clips, per_class: int, rng: np.random.Generator
) -> np.ndarray:
    """`per_class` lignes par classe, triées par (label, video_id) comme les vraies grilles."""
    shuffled = rng.permutation(len(clips.label))
    rows = np.concatenate(
        [
            shuffled[clips.label[shuffled] == c][:per_class]
            for c in np.unique(clips.label)
        ]
    )
    return rows[np.lexsort((clips.video_id[rows], clips.label[rows]))]


def make_fake_data(
    out: Path, cfg: FakeConfig, groups: Mapping[str, GroupTemplates] | None = None
) -> None:
    """Écrit l'arbre complet (ViT-B). Refuse un dossier non vide, pour ne rien écraser."""
    templates = _templates(cfg)
    if groups:
        cfg, templates = _use_groups(cfg, groups)
    if 2 * cfg.num_pairs > cfg.num_classes:
        raise ValueError("num_pairs demande 2 classes par paire")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} n'est pas vide")
    splits = out / "splits"
    splits.mkdir(parents=True)
    (out / FAKE_MARKER).touch()
    labels = {str(i): template for i, template in enumerate(templates)}
    (splits / "labels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")

    rng = np.random.default_rng([cfg.seed, 0])
    corners = 0.5 * rng.normal(size=(2, 2, cfg.dim))
    offsets = corners - corners.mean(axis=(0, 1))
    first_id = 1
    for seed, (split, per_class, grid_per_class) in enumerate(
        (
            ("train", cfg.train_per_class, cfg.grid_train_per_class),
            ("val", cfg.val_per_class, cfg.grid_val_per_class),
        )
    ):
        clips = _make_clips(cfg, per_class, first_id, rng)
        first_id += len(clips.label)
        features = _all_features(cfg, clips, split_seed=seed)
        folder = out / POOLED / "features" / "vitb" / split
        _write_split(folder, splits / f"{split}.csv", clips, templates, features)

        rows = _pick_grid_rows(clips, grid_per_class, rng)
        grids = {
            key: _to_grid(x[rows], offsets)
            for key, x in features.items()
            if key != "dinov3_frame_cls"  # absent des vraies grilles
        }
        _write_split(
            out / GRIDS / "features" / "vitb" / f"grid_{split}",
            splits / f"grid_{split}.csv",
            clips.take(rows),
            templates,
            grids,
            extra={f"{split}_row": rows},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Génère un arbre RECVIS_DATA factice.")
    parser.add_argument(
        "--out", type=Path, required=True, help="dossier vide ou à créer"
    )
    parser.add_argument("--dim", type=int, default=FakeConfig.dim)
    parser.add_argument("--seed", type=int, default=FakeConfig.seed)
    args = parser.parse_args()
    groups = read_group_templates() if CLASS_GROUPS.exists() else None
    if groups is None:
        print(f"{CLASS_GROUPS.name} absent : classes génériques")
    make_fake_data(args.out, FakeConfig(dim=args.dim, seed=args.seed), groups)
    print(f"Écrit. export RECVIS_DATA={args.out.resolve()}")


if __name__ == "__main__":
    main()
