"""Entraîne une tête sur features gelées et écrit results/<run_id>/.

    uv run python -m src.train --config configs/baseline.yaml --set encoder=vjepa
    uv run python -m src.train --config configs/baseline.yaml --sweep --final

Sans option : un run avec `optim` et `seed`, évalué selon `fit` (inner ou full).
--sweep : choisit lr et weight_decay sur le split interne du train, sans jamais lire la val.
--final : entraîne sur tout le train avec chaque `final_seeds` et évalue sur la val.
Les deux ensemble : les runs finaux utilisent les valeurs choisies par le sweep.
"""

import argparse
import itertools
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from src.config import ExperimentConfig, OptimConfig, Variant, load_config
from src.data import FeatureSet, Standardizer, inner_split, load_split
from src.groups import ClassGroup, load_groups, read_labels
from src.heads import FixedLengthError, build_head, count_params
from src.metrics import evaluate, top1
from src.runs import RESULTS_DIR, finish_run, start_run

EVAL_BATCH = 4096


class DivergedError(RuntimeError):
    """La loss n'est plus finie."""


@dataclass(frozen=True)
class Problem:
    """Données d'un entraînement : lignes d'apprentissage, lignes d'évaluation, normalisation."""

    train: FeatureSet
    train_rows: Tensor
    held_out: FeatureSet
    held_out_rows: Tensor
    held_out_name: str
    standardize: Standardizer
    num_classes: int


def make_problem(
    cfg: ExperimentConfig,
    eval_variants: Sequence[Variant],
    num_classes: int,
    device: torch.device,
) -> Problem:
    """fit=inner n'ouvre que le train ; fit=full évalue sur la val."""
    # orig sert toujours à calculer les statistiques de normalisation.
    needed: tuple[Variant, ...] = ("orig", cfg.train_variant)
    if cfg.fit == "inner":
        needed = (*needed, *eval_variants)
    train = load_split(cfg.encoder, cfg.size, "train", needed, device)
    if cfg.fit == "inner":
        fit_rows, eval_rows = inner_split(
            train.y.cpu().numpy(), cfg.inner_split.fraction, cfg.inner_split.seed
        )
        held_out, name = train, "inner"
    else:
        held_out = load_split(cfg.encoder, cfg.size, "val", eval_variants, device)
        fit_rows, eval_rows = np.arange(len(train)), np.arange(len(held_out))
        name = "val"
    rows = torch.from_numpy(fit_rows).to(device)
    return Problem(
        train=train,
        train_rows=rows,
        held_out=held_out,
        held_out_rows=torch.from_numpy(eval_rows).to(device),
        held_out_name=name,
        standardize=Standardizer.fit(train, rows),
        num_classes=num_classes,
    )


def train_head(
    cfg: ExperimentConfig, optim: OptimConfig, problem: Problem
) -> tuple[nn.Module, list[float]]:
    """AdamW et cosinus par pas, sans arrêt anticipé. Renvoie la tête et la loss par époque."""
    fs, rows = problem.train, problem.train_rows
    device = rows.device
    torch.manual_seed(cfg.seed)  # initialisation et dropout
    head = build_head(
        cfg.head.name,
        fs.dim,
        fs.tokens(cfg.train_variant),
        problem.num_classes,
        size=cfg.head.size,
    ).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=optim.lr, weight_decay=optim.weight_decay
    )
    steps = optim.epochs * -(-len(rows) // optim.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    order = torch.Generator().manual_seed(cfg.seed)
    times = fs.spec.times(cfg.train_variant).to(device)
    losses = []
    for _ in range(optim.epochs):
        total = torch.zeros((), device=device)
        shuffled = rows[torch.randperm(len(rows), generator=order).to(device)]
        for batch in shuffled.split(optim.batch_size):
            x = problem.standardize(fs.get(batch, cfg.train_variant))
            loss = nn.functional.cross_entropy(head(x, times), fs.y[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.detach() * len(batch)
        losses.append(float(total) / len(rows))
        if not np.isfinite(losses[-1]):
            raise DivergedError(f"loss non finie, lr={optim.lr}")
    return head.eval(), losses


@torch.no_grad()
def predict(head: nn.Module, problem: Problem, variant: Variant) -> np.ndarray:
    """Logits float32 [N, K] sur les lignes d'évaluation."""
    fs = problem.held_out
    times = fs.spec.times(variant).to(problem.held_out_rows.device)
    blocks = [
        head(problem.standardize(fs.get(rows, variant)), times).cpu()
        for rows in problem.held_out_rows.split(EVAL_BATCH)
    ]
    return torch.cat(blocks).numpy()


def run_one(
    cfg: ExperimentConfig,
    problem: Problem,
    groups: Mapping[str, ClassGroup],
    debug: bool = False,
    results_dir: Path = RESULTS_DIR,
) -> Path:
    """Un entraînement, évalué sur chaque `eval_variants`.

    predictions.npz garde les classes prédites par clip, pour `paired_bootstrap`.
    """
    run_dir = start_run(cfg, debug=debug, results_dir=results_dir)
    start = time.perf_counter()
    head, losses = train_head(cfg, cfg.optim, problem)
    rows = problem.held_out_rows
    y = problem.held_out.y[rows].cpu().numpy()
    variants: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}
    for variant in cfg.eval_variants:
        try:
            logits = predict(head, problem, variant)
        except FixedLengthError as error:  # concat et mlp sur stride
            print(f"  {variant} : non évalué ({error})")
            variants[variant] = None
            continue
        variants[variant] = evaluate(logits, y, groups)
        predictions[variant] = logits.argmax(1).astype(np.int16)
        print(f"  {variant} : top-1 = {variants[variant]['top1']:.4f}")
    np.savez_compressed(
        run_dir / "predictions.npz",
        y=y,
        video_id=problem.held_out.video_id[rows].cpu().numpy(),
        **predictions,
    )
    metrics = {
        "params": count_params(head),
        "train": {"n": len(problem.train_rows), "loss": losses},
        "eval": {
            "split": problem.held_out_name,
            "n": len(y),
            "variants": variants,
        },
        "seconds": time.perf_counter() - start,
    }
    finish_run(run_dir, metrics)
    print(f"  écrit : {run_dir}")
    return run_dir


def run_sweep(
    cfg: ExperimentConfig,
    problem: Problem,
    debug: bool = False,
    results_dir: Path = RESULTS_DIR,
) -> OptimConfig:
    """Grille lr x weight_decay ; le meilleur top-1 interne sur `train_variant` gagne."""
    if problem.held_out_name != "inner":
        raise ValueError("le sweep doit se faire sur le split interne, pas sur la val")
    run_dir = start_run(
        replace(cfg, name=f"{cfg.name}-sweep"), debug=debug, results_dir=results_dir
    )
    y = problem.held_out.y[problem.held_out_rows].cpu().numpy()
    trials: list[dict[str, float | None]] = []
    for lr, weight_decay in itertools.product(cfg.sweep.lr, cfg.sweep.weight_decay):
        optim = replace(cfg.optim, lr=lr, weight_decay=weight_decay)
        score: float | None = None
        try:
            head, _ = train_head(cfg, optim, problem)
            logits = predict(head, problem, cfg.train_variant)
            score = top1(logits, y) if np.isfinite(logits).all() else None
        except DivergedError as error:
            print(f"  {error}")
        trials.append({"lr": lr, "weight_decay": weight_decay, "top1": score})
        print(f"  lr={lr:g} wd={weight_decay:g} : top-1 interne = {score}")
    valid = [t for t in trials if t["top1"] is not None]
    if not valid:
        raise DivergedError("tous les essais du sweep ont divergé")
    best = max(valid, key=lambda t: t["top1"])
    if len(cfg.sweep.lr) > 1 and best["lr"] in (min(cfg.sweep.lr), max(cfg.sweep.lr)):
        print("  ATTENTION : meilleur lr au bord de la grille, l'élargir")
    finish_run(run_dir, {"trials": trials, "best": best})
    print(f"  écrit : {run_dir}")
    return replace(cfg.optim, lr=best["lr"], weight_decay=best["weight_decay"])


def run_experiment(
    cfg: ExperimentConfig,
    groups: Mapping[str, ClassGroup],
    num_classes: int,
    device: torch.device,
    sweep: bool = False,
    final: bool = False,
    debug: bool = False,
    results_dir: Path = RESULTS_DIR,
) -> list[Path]:
    """Sweep et/ou runs finaux ; un seul run si aucun des deux. Renvoie les dossiers de run."""
    if cfg.task != "classification":
        raise NotImplementedError(f"task={cfg.task} n'est pas encore implémentée")
    if sweep:
        print("sweep")
        inner = replace(cfg, fit="inner")
        problem = make_problem(inner, (cfg.train_variant,), num_classes, device)
        best = run_sweep(inner, problem, debug, results_dir)
        cfg = replace(cfg, optim=best)
        del problem  # libère le GPU avant de recharger les données
        if not final:
            return []
    if final:
        cfg = replace(cfg, fit="full")
    problem = make_problem(cfg, cfg.eval_variants, num_classes, device)
    runs = []
    for seed in cfg.final_seeds if final else (cfg.seed,):
        print(
            f"{cfg.encoder} {cfg.size} {cfg.head.name} ({cfg.head.size}) seed={seed} fit={cfg.fit}"
        )
        seeded = replace(cfg, seed=seed)
        runs.append(run_one(seeded, problem, groups, debug, results_dir))
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîne une tête sur features.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--set", nargs="+", action="extend", default=[], metavar="CLÉ=VALEUR"
    )
    parser.add_argument("--sweep", action="store_true", help="choisit lr et wd")
    parser.add_argument("--final", action="store_true", help="tout le train, puis val")
    parser.add_argument(
        "--debug", action="store_true", help="accepte un arbre Git modifié"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    labels = read_labels()
    run_experiment(
        cfg,
        load_groups(labels),
        len(labels),
        torch.device(args.device),
        sweep=args.sweep,
        final=args.final,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()
