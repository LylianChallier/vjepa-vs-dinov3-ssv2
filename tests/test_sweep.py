import json
import sys
from pathlib import Path

import pytest

from src import paths, sweep
from src.config import ExperimentConfig, load_config
from src.sweep import find_selection, run_finals, run_search
from src.training import DivergenceError

BASELINE = Path(__file__).parent.parent / "configs" / "baseline.yaml"
FAST = [
    "optim.batch_size=128",
    "optim.epochs=5",
    "sweep.lr=[1.0e-5, 3.0e-3, 1.0e-2]",
    "sweep.weight_decay=[1.0e-3, 1.0e-1]",
    "final_seeds=[0, 1]",
]


def _configs(
    *overrides: str, heads: tuple[str, ...] = ("mean",)
) -> list[ExperimentConfig]:
    return [load_config(BASELINE, [*FAST, *overrides, f"head.name={h}"]) for h in heads]


def _metrics(run_dir: Path) -> dict:
    return json.loads((run_dir / "metrics.json").read_text())


@pytest.fixture
def train_only(
    fake_tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Arbre sans aucun fichier de la val."""
    root = tmp_path / "train_only"
    features = root / paths.POOLED / "features" / "vitb"
    features.mkdir(parents=True)
    (features / "train").symlink_to(
        fake_tree / paths.POOLED / "features" / "vitb" / "train"
    )
    (root / "splits").symlink_to(fake_tree / "splits")
    (root / paths.FAKE_MARKER).touch()
    monkeypatch.setenv(paths.ENV_VAR, str(root))
    return root


def test_search_scores_the_grid_without_the_val(
    train_only: Path, fake_groups: Path, tmp_path: Path
) -> None:
    results = tmp_path / "results"
    run_dirs = run_search(
        _configs("encoder=vjepa", heads=("mean", "concat")),
        results_dir=results,
        groups_path=fake_groups,
    )
    assert len(run_dirs) == 2
    metrics = _metrics(run_dirs[0])
    assert metrics["kind"] == "sweep" and metrics["eval"] == {
        "split": "inner_val",
        "n": 96,
    }
    assert len(metrics["scores"]) == 6
    top1 = {(s["lr"], s["weight_decay"]): s["top1"] for s in metrics["scores"]}
    best = metrics["best"]
    assert best["top1"] == max(top1.values()) == top1[best["lr"], best["weight_decay"]]
    assert best["lr"] > 1e-5 and top1[1e-5, 1e-3] < 0.5  # LR trop faible : mal entraîné


def test_finals_use_the_selection_on_the_val(
    fake_data: Path, fake_groups: Path, tmp_path: Path
) -> None:
    configs = _configs("encoder=dinov3")
    with pytest.raises(FileNotFoundError, match="lancer d'abord la recherche"):
        run_finals(configs, results_dir=tmp_path, groups_path=fake_groups)
    (search_dir,) = run_search(configs, results_dir=tmp_path, groups_path=fake_groups)
    best = _metrics(search_dir)["best"]

    finals = [_metrics(p) for p in run_finals(configs, False, tmp_path, fake_groups)]
    assert [m["seed"] for m in finals] == [0, 1]
    for metrics in finals:
        assert (metrics["lr"], metrics["weight_decay"]) == (
            best["lr"],
            best["weight_decay"],
        )
        assert metrics["eval"]["split"] == "val"
        assert metrics["n_train"] == 24 * 40  # tout le train, split interne compris
        assert set(metrics["eval"]["variants"]) == {
            "orig",
            "reverse",
            "shuffle",
            "stride",
        }


def test_selection_requires_the_same_protocol(
    fake_data: Path, fake_groups: Path, tmp_path: Path
) -> None:
    configs = _configs()
    run_search(configs, results_dir=tmp_path, groups_path=fake_groups)
    assert find_selection(configs[0], scratch=True, results_dir=tmp_path)
    with pytest.raises(FileNotFoundError):  # autre protocole
        find_selection(_configs("optim.epochs=6")[0], True, tmp_path)
    with pytest.raises(
        FileNotFoundError
    ):  # sweep factice ou debug, jamais pour un vrai run
        find_selection(configs[0], False, tmp_path)


def test_edges() -> None:
    grids = {"lr": [1.0, 2.0, 3.0], "weight_decay": [0.1, 0.2]}
    assert sweep._edges({"lr": 3.0, "weight_decay": 0.1}, grids) == ["lr"]
    assert sweep._edges({"lr": 2.0, "weight_decay": 0.1}, grids) == []


def test_diverging_points_are_skipped(
    fake_data: Path, fake_groups: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = sweep.train_and_evaluate

    def flaky(cfg: ExperimentConfig, *args: object) -> tuple:
        if cfg.optim.lr == 1e-2:
            raise DivergenceError("loss = nan")
        return original(cfg, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(sweep, "train_and_evaluate", flaky)
    with pytest.warns(UserWarning, match="loss = nan"):
        (run_dir,) = run_search(
            _configs(), results_dir=tmp_path, groups_path=fake_groups
        )
    metrics = _metrics(run_dir)
    assert [s["top1"] is None for s in metrics["scores"]] == [False] * 4 + [True] * 2
    assert metrics["best"]["lr"] == 3e-3


def test_unknown_names_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    argv = [
        "sweep",
        "--config",
        str(BASELINE),
        "--encoders",
        "dinov3,resnet",
        "--heads",
        "mean",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        sweep.main()
