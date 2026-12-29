"""Un run : charge les features, entraîne une tête, évalue et écrit results/<run_id>/.

uv run python -m src.train --config configs/baseline.yaml --set encoder=vjepa [--debug]
"""

import argparse
import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from src.config import ExperimentConfig, load_config
from src.data import FeatureSet, Standardizer, inner_split, load_split
from src.groups import CLASS_GROUPS, ClassGroup, load_groups, read_labels
from src.heads import FixedLengthError, build_head, count_params
from src.metrics import evaluate
from src.paths import is_fake_data
from src.runs import RESULTS_DIR, finish_run, start_run
from src.training import fit, predict, seed_everything

DEBUG_CLIPS = 2000


@dataclass(frozen=True)
class RunData:
    """Features d'un encodeur, lignes d'entraînement et d'évaluation, normalisation."""

    train: FeatureSet
    train_rows: Tensor
    evaluation: FeatureSet  # le train lui-même quand fit = inner
    eval_rows: Tensor
    eval_split: str  # "inner_val" ou "val"
    std: Standardizer


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _debug_subset(rows: np.ndarray) -> np.ndarray:
    return np.sort(np.random.default_rng(0).permutation(rows)[:DEBUG_CLIPS])


def load_data(
    cfg: ExperimentConfig, device: torch.device, debug: bool = False
) -> RunData:
    """Charge ce que demande `cfg`. Avec fit = inner, aucun fichier de la val n'est ouvert."""
    needed = tuple(dict.fromkeys(("orig", cfg.train_variant)))
    if cfg.fit == "inner":
        variants = tuple(dict.fromkeys((*needed, *cfg.eval_variants)))
        train = evaluation = load_split(
            cfg.encoder, cfg.size, "train", variants, device
        )
        split = cfg.inner_split
        rows, eval_rows = inner_split(train.y.cpu().numpy(), split.fraction, split.seed)
    else:
        train = load_split(cfg.encoder, cfg.size, "train", needed, device)
        evaluation = load_split(cfg.encoder, cfg.size, "val", cfg.eval_variants, device)
        rows, eval_rows = np.arange(len(train)), np.arange(len(evaluation))
    if debug:
        rows, eval_rows = _debug_subset(rows), _debug_subset(eval_rows)
    train_rows = torch.from_numpy(rows).to(device)
    return RunData(
        train=train,
        train_rows=train_rows,
        evaluation=evaluation,
        eval_rows=torch.from_numpy(eval_rows).to(device),
        eval_split="inner_val" if cfg.fit == "inner" else "val",
        std=Standardizer.fit(train, train_rows),
    )


def train_and_evaluate(
    cfg: ExperimentConfig,
    data: RunData,
    groups: Mapping[str, ClassGroup],
    num_classes: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Entraîne et évalue, sans rien écrire. Renvoie (métriques, prédictions par clip)."""
    if cfg.task != "classification":
        raise NotImplementedError(f"tâche {cfg.task!r} : prévue à l'étape 9 de plan.md")
    spec, device = data.train.spec, data.train_rows.device
    seed_everything(cfg.seed)
    tokens = data.train.tokens(cfg.train_variant)
    head = build_head(cfg.head.name, data.train.dim, tokens, num_classes).to(device)

    def batch(idx: Tensor) -> tuple[Tensor, Tensor]:
        rows = data.train_rows[idx.to(device)]
        return data.std(data.train.get(rows, cfg.train_variant)), data.train.y[rows]

    start = time.perf_counter()
    train_times = spec.times(cfg.train_variant).to(device)
    losses = fit(head, batch, len(data.train_rows), train_times, cfg.optim, cfg.seed)
    seconds = time.perf_counter() - start

    y = data.evaluation.y[data.eval_rows].cpu().numpy()
    predictions = {
        "video_id": data.evaluation.video_id[data.eval_rows].cpu().numpy(),
        "label": y,
    }
    variants: dict[str, Any] = {}
    for variant in cfg.eval_variants:
        times = spec.times(variant).to(device)
        try:
            logits = predict(
                head, data.evaluation, data.eval_rows, variant, data.std, times
            ).numpy()
        except FixedLengthError as error:
            warnings.warn(f"variante {variant} non évaluée : {error}", stacklevel=2)
            variants[variant] = None
            continue
        variants[variant] = evaluate(logits, y, groups)
        predictions[variant] = logits.argmax(1).astype(np.int16)

    metrics = {
        "task": cfg.task,
        "encoder": cfg.encoder,
        "size": cfg.size,
        "head": cfg.head.name,
        "n_params": count_params(head),
        "seed": cfg.seed,
        "fit": cfg.fit,
        "train_variant": cfg.train_variant,
        "lr": cfg.optim.lr,
        "weight_decay": cfg.optim.weight_decay,
        "n_train": len(data.train_rows),
        "final_loss": losses[-1],
        "seconds": round(seconds, 2),
        "eval": {"split": data.eval_split, "n": len(y), "variants": variants},
    }
    return metrics, predictions


def run(
    cfg: ExperimentConfig,
    data: RunData | None = None,
    debug: bool = False,
    results_dir: Path = RESULTS_DIR,
    groups_path: Path = CLASS_GROUPS,
) -> Path:
    """Run complet, écrit sur disque. `data` évite de recharger les features entre deux runs.

    Un run sur données factices est toujours rangé dans debug-*, jamais parmi les résultats.
    """
    if debug:
        cfg = replace(cfg, optim=replace(cfg.optim, epochs=1))
    labels = read_labels()
    groups = load_groups(labels, groups_path)
    run_dir = start_run(cfg, debug=debug or is_fake_data(), results_dir=results_dir)
    if data is None:
        data = load_data(cfg, pick_device(), debug)
    metrics, predictions = train_and_evaluate(cfg, data, groups, len(labels))
    np.savez_compressed(run_dir / "preds.npz", **predictions)
    finish_run(run_dir, {"run_id": run_dir.name, **metrics})
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîne et évalue une tête.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--set", action="append", default=[], metavar="CLÉ=VALEUR", dest="overrides"
    )
    parser.add_argument("--debug", action="store_true", help="2 000 clips, 1 epoch")
    args = parser.parse_args()
    run_dir = run(load_config(args.config, args.overrides), debug=args.debug)
    print(run_dir)


if __name__ == "__main__":
    main()
