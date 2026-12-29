"""Recherche LR x WD sur le split interne du train, puis runs finaux sur la val.

uv run python -m src.sweep --config configs/baseline.yaml \\
    --encoders dinov3,vjepa --heads mean,concat [--estimate | --final]

1. --estimate : mesure une epoch par couple encodeur-tête, affiche la durée prévue, s'arrête.
2. sans option : recherche LR x WD. La val n'est jamais ouverte.
3. --final : un run par seed avec le LR et le WD choisis à l'étape 2, évalué sur la val.
"""

import argparse
import json
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import Any

from src.config import ExperimentConfig, load_config
from src.encoders import ENCODERS
from src.groups import CLASS_GROUPS, ClassGroup, load_groups, read_labels
from src.heads import HEADS
from src.paths import is_fake_data
from src.runs import RESULTS_DIR, finish_run, start_run
from src.train import RunData, load_data, pick_device, run, train_and_evaluate
from src.training import DivergenceError

APPROVAL_LIMIT_S = 15 * 60  # au-delà, AGENTS.md exige un accord explicite


def search_config(cfg: ExperimentConfig) -> ExperimentConfig:
    """Config de la recherche : split interne, évaluation sur la variante d'entraînement."""
    return replace(
        cfg, name=f"sweep-{cfg.name}", fit="inner", eval_variants=(cfg.train_variant,)
    )


def _edges(
    best: Mapping[str, float], grids: Mapping[str, Sequence[float]]
) -> list[str]:
    """Hyperparamètres dont le meilleur choix est au bord de sa grille.

    Une grille de moins de 3 valeurs n'a pas d'intérieur : elle n'est pas signalée.
    """
    return [
        name
        for name, grid in grids.items()
        if len(grid) >= 3 and best[name] in (min(grid), max(grid))
    ]


def search(
    cfg: ExperimentConfig,
    data: RunData,
    groups: Mapping[str, ClassGroup],
    num_classes: int,
) -> dict[str, Any]:
    """Évalue toute la grille. À égalité, garde le premier point (LR puis WD croissants)."""
    start = time.perf_counter()
    grids = {"lr": sorted(cfg.sweep.lr), "weight_decay": sorted(cfg.sweep.weight_decay)}
    scores: list[dict[str, float | None]] = []
    metrics: dict[str, Any] = {}
    for lr, weight_decay in product(grids["lr"], grids["weight_decay"]):
        point = replace(cfg, optim=replace(cfg.optim, lr=lr, weight_decay=weight_decay))
        top1 = None
        try:
            metrics, _ = train_and_evaluate(point, data, groups, num_classes)
            top1 = metrics["eval"]["variants"][cfg.train_variant]["top1"]
        except DivergenceError as error:
            warnings.warn(f"{cfg.encoder}/{cfg.head.name} : {error}", stacklevel=2)
        scores.append({"lr": lr, "weight_decay": weight_decay, "top1": top1})
    valid = [score for score in scores if score["top1"] is not None]
    if not valid:
        raise DivergenceError(
            f"{cfg.encoder}/{cfg.head.name} : toute la grille diverge"
        )
    best = max(valid, key=lambda score: score["top1"])
    return {
        "kind": "sweep",
        **{key: metrics[key] for key in ("encoder", "size", "head", "train_variant")},
        **{key: metrics[key] for key in ("n_params", "n_train", "seed")},
        "eval": {key: metrics["eval"][key] for key in ("split", "n")},
        "scores": scores,
        "best": best,
        "at_edge": _edges(best, grids),
        "seconds": round(time.perf_counter() - start, 2),
    }


def find_selection(
    cfg: ExperimentConfig, scratch: bool, results_dir: Path
) -> dict[str, float]:
    """Meilleur point du dernier sweep terminé qui a exactement cette config."""
    wanted = search_config(cfg)
    for path in sorted(
        results_dir.glob("*sweep-*/metrics.json"), key=_timestamp, reverse=True
    ):
        if path.parent.name.startswith("debug-") != scratch:
            continue
        if load_config(path.parent / "config.yaml") == wanted:
            return json.loads(path.read_text(encoding="utf-8"))["best"]
    raise FileNotFoundError(
        f"aucun sweep terminé avec cette config pour {cfg.encoder}/{cfg.head.name} "
        f"dans {results_dir} : lancer d'abord la recherche, sans --final"
    )


def _timestamp(path: Path) -> str:
    """Horodatage AAAAMMJJ-HHMMSS, à la fin du run_id."""
    return path.parent.name[-15:]


def estimate(
    cfg: ExperimentConfig,
    data: RunData,
    groups: Mapping[str, ClassGroup],
    num_classes: int,
) -> tuple[float, float]:
    """Secondes prévues (recherche, runs finaux), hors chargement des features."""
    one_epoch = replace(search_config(cfg), optim=replace(cfg.optim, epochs=1))
    train_and_evaluate(one_epoch, data, groups, num_classes)  # chauffe, non mesurée
    start = time.perf_counter()
    metrics, _ = train_and_evaluate(one_epoch, data, groups, num_classes)
    epoch = metrics["seconds"]
    evaluation = max(0.0, time.perf_counter() - start - epoch)
    points = len(cfg.sweep.lr) * len(cfg.sweep.weight_decay)
    search_s = points * (cfg.optim.epochs * epoch + evaluation)
    full_epoch = epoch * len(data.train) / metrics["n_train"]
    # La val fait environ 1,5 fois le split interne : compter 2 par variante.
    final_evaluation = 2 * len(cfg.eval_variants) * evaluation
    final_s = len(cfg.final_seeds) * (cfg.optim.epochs * full_epoch + final_evaluation)
    return search_s, final_s


def run_search(
    configs: Sequence[ExperimentConfig],
    debug: bool = False,
    results_dir: Path = RESULTS_DIR,
    groups_path: Path = CLASS_GROUPS,
) -> list[Path]:
    """Recherche pour chaque tête d'un même encodeur, features chargées une seule fois."""
    labels = read_labels()
    groups = load_groups(labels, groups_path)
    data: RunData | None = None
    paths = []
    for cfg in map(search_config, configs):
        run_dir = start_run(cfg, debug=debug or is_fake_data(), results_dir=results_dir)
        data = data or load_data(cfg, pick_device(), debug)
        result = search(cfg, data, groups, len(labels))
        finish_run(run_dir, {"run_id": run_dir.name, **result})
        best = result["best"]
        print(
            f"{cfg.encoder}/{cfg.head.name} : top-1 interne {best['top1']:.4f} "
            f"avec LR {best['lr']:g}, WD {best['weight_decay']:g} ({result['seconds']:.0f} s)"
        )
        if result["at_edge"]:
            print(
                f"  AU BORD DE LA GRILLE {result['at_edge']} : l'élargir pour tous les encodeurs"
            )
        paths.append(run_dir)
    return paths


def run_finals(
    configs: Sequence[ExperimentConfig],
    debug: bool = False,
    results_dir: Path = RESULTS_DIR,
    groups_path: Path = CLASS_GROUPS,
) -> list[Path]:
    """Un run par tête et par seed d'un même encodeur, sur tout le train, évalué sur la val."""
    scratch = debug or is_fake_data()
    selections = [find_selection(cfg, scratch, results_dir) for cfg in configs]
    data: RunData | None = None
    paths = []
    for cfg, best in zip(configs, selections, strict=True):
        optim = replace(cfg.optim, lr=best["lr"], weight_decay=best["weight_decay"])
        final = replace(cfg, fit="full", optim=optim)
        data = data or load_data(final, pick_device(), debug)
        for seed in cfg.final_seeds:
            seeded = replace(final, seed=seed)
            paths.append(run(seeded, data, debug, results_dir, groups_path))
            print(paths[-1].name)
    return paths


def print_estimate(by_encoder: Iterable[Sequence[ExperimentConfig]]) -> None:
    """Affiche la durée prévue de tout le sweep, sans rien écrire dans results/."""
    labels = read_labels()
    groups = load_groups(labels)
    totals = [0.0, 0.0]
    for configs in by_encoder:
        start = time.perf_counter()
        data = load_data(search_config(configs[0]), pick_device())
        loading = time.perf_counter() - start
        totals = [total + loading for total in totals]
        for cfg in configs:
            seconds = estimate(cfg, data, groups, len(labels))
            totals = [total + s for total, s in zip(totals, seconds, strict=True)]
            print(
                f"{cfg.encoder}/{cfg.head.name} : recherche {seconds[0] / 60:.1f} min, "
                f"runs finaux {seconds[1] / 60:.1f} min"
            )
    print(
        f"Total, chargement compris : {totals[0] / 60:.1f} + {totals[1] / 60:.1f} min"
    )
    if sum(totals) > APPROVAL_LIMIT_S:
        print(
            "Plus de 15 min : accord explicite nécessaire avant de lancer (AGENTS.md)."
        )


def _names(known: Iterable[str]) -> Callable[[str], list[str]]:
    """Type argparse : liste séparée par des virgules, limitée à `known`."""

    def parse(text: str) -> list[str]:
        names = text.split(",")
        if unknown := [name for name in names if name not in known]:
            raise argparse.ArgumentTypeError(
                f"{unknown} inconnu, attendu {list(known)}"
            )
        return names

    return parse


def main() -> None:
    parser = argparse.ArgumentParser(description="Recherche LR x WD, puis runs finaux.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--encoders", type=_names(ENCODERS), required=True)
    parser.add_argument("--heads", type=_names(HEADS), required=True)
    parser.add_argument(
        "--set", action="append", default=[], metavar="CLÉ=VALEUR", dest="overrides"
    )
    parser.add_argument("--debug", action="store_true", help="2 000 clips, 1 epoch")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--estimate", action="store_true", help="durée prévue, sans lancer"
    )
    mode.add_argument(
        "--final", action="store_true", help="runs finaux, évalués sur la val"
    )
    args = parser.parse_args()

    overrides = [*args.overrides, *(["optim.epochs=1"] if args.debug else [])]
    by_encoder = [
        [
            load_config(
                args.config, [*overrides, f"encoder={encoder}", f"head.name={head}"]
            )
            for head in args.heads
        ]
        for encoder in args.encoders
    ]
    if args.estimate:
        print_estimate(by_encoder)
        return
    launch = run_finals if args.final else run_search
    for configs in by_encoder:  # un encodeur à la fois en mémoire
        launch(configs, debug=args.debug)


if __name__ == "__main__":
    main()
