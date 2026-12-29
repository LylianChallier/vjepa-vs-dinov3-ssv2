"""Écriture de results/<run_id>/ : config.yaml, git_hash.txt, metrics.json."""

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import ExperimentConfig, dump_config

REPO_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_DIR / "results"
GIT_TIMEOUT_S = 10


class DirtyTreeError(RuntimeError):
    """Des fichiers suivis sont modifiés : le hash Git ne décrirait pas le code exécuté."""


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_S,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} a échoué : {result.stderr.strip()}")
    return result.stdout.strip()


def git_hash(repo: Path = REPO_DIR, allow_dirty: bool = False) -> str:
    """Hash de HEAD, suffixé par `-dirty` si l'arbre est modifié et que c'est permis."""
    commit = _git(repo, "rev-parse", "HEAD")
    changes = _git(repo, "status", "--porcelain", "-uno")
    if not changes:
        return commit
    if not allow_dirty:
        raise DirtyTreeError(
            f"Commiter avant de lancer un run (ou --debug) :\n{changes}"
        )
    return f"{commit}-dirty"


def make_run_id(cfg: ExperimentConfig, debug: bool, now: datetime) -> str:
    head = cfg.head.name
    if cfg.head.size != "default":
        head += f"_{cfg.head.size}"
    parts = [
        cfg.name,
        cfg.encoder,
        cfg.size,
        head,
        cfg.train_variant,
        f"s{cfg.seed}",
    ]
    prefix = "debug-" if debug else ""
    return f"{prefix}{'-'.join(parts)}-{now:%Y%m%d-%H%M%S}"


def start_run(
    cfg: ExperimentConfig,
    debug: bool = False,
    results_dir: Path = RESULTS_DIR,
    repo: Path = REPO_DIR,
    now: datetime | None = None,
) -> Path:
    """Crée le dossier du run avant l'entraînement : le hash est celui du code qui démarre.

    Lève DirtyTreeError hors debug si l'arbre est modifié, FileExistsError si le dossier existe.
    """
    commit = git_hash(repo, allow_dirty=debug)
    run_dir = results_dir / make_run_id(cfg, debug, now or datetime.now())
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.yaml").write_text(dump_config(cfg), encoding="utf-8")
    (run_dir / "git_hash.txt").write_text(f"{commit}\n", encoding="utf-8")
    return run_dir


def finish_run(run_dir: Path, metrics: dict[str, Any]) -> None:
    """Écrit metrics.json, une seule fois. Un dossier sans ce fichier est un run interrompu."""
    text = json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False)
    with (run_dir / "metrics.json").open("x", encoding="utf-8") as f:
        f.write(text + "\n")
