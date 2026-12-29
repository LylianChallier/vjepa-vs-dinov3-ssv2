import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src import train
from src.config import ExperimentConfig, load_config
from src.groups import ClassGroup
from src.train import make_problem, run_experiment, train_head
from tests.conftest import FAKE

BASELINE = Path(__file__).parent.parent / "configs" / "baseline.yaml"
CPU = torch.device("cpu")
PAIRS = tuple((2 * p, 2 * p + 1) for p in range(FAKE.num_pairs))
GROUPS = {
    "G1": ClassGroup(
        classes=tuple(range(2 * FAKE.num_pairs)),
        pairs=PAIRS,
        reverse_partner=dict(PAIRS) | {b: a for a, b in PAIRS},
    ),
    "G4": ClassGroup(
        classes=tuple(range(2 * FAKE.num_pairs, FAKE.num_classes)),
        pairs=(),
        reverse_partner={},
    ),
}


def _config(*overrides: str) -> ExperimentConfig:
    quick = ["optim.epochs=8", "optim.batch_size=64", "optim.lr=1.0e-2"]
    return load_config(BASELINE, [*quick, *overrides])


def _run(cfg: ExperimentConfig, out: Path, **kw: Any) -> list[dict[str, Any]]:
    runs = run_experiment(
        cfg, GROUPS, FAKE.num_classes, CPU, debug=True, results_dir=out, **kw
    )
    return [json.loads((r / "metrics.json").read_text()) for r in runs]


def test_order_free_head_fails_on_pairs_only(fake_data: Path, tmp_path: Path) -> None:
    """Par image, seule une tête sensible à l'ordre sépare les paires."""
    (mean,) = _run(_config(), tmp_path / "a")
    (halves,) = _run(_config("head.name=halves"), tmp_path / "b")
    mean_orig = mean["eval"]["variants"]["orig"]
    halves_eval = halves["eval"]["variants"]
    assert mean_orig["groups"]["G4"]["top1"] > 0.9
    assert abs(mean_orig["pairs"]["G1"]["acc"] - 0.5) < 0.15
    assert halves_eval["orig"]["pairs"]["G1"]["acc"] > 0.9
    # Vidéo inversée : prédite comme la partenaire.
    assert halves_eval["reverse"]["to_partner"]["G1"]["within_pair"] > 0.9
    assert halves_eval["orig"]["to_partner"]["G1"]["within_pair"] < 0.1


def test_video_encoder_separates_pairs_without_order(
    fake_data: Path, tmp_path: Path
) -> None:
    (run,) = _run(_config("encoder=vjepa"), tmp_path)
    assert run["eval"]["variants"]["orig"]["pairs"]["G1"]["acc"] > 0.9


def test_sweep_then_final(
    fake_data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []
    real = train.load_split

    def spy(encoder: str, size: str, split: Any, *args: Any) -> Any:
        opened.append(split)
        return real(encoder, size, split, *args)

    monkeypatch.setattr(train, "load_split", spy)
    cfg = _config("sweep.lr=[1.0e-5, 1.0e-2]", "sweep.weight_decay=[1.0e-3]")
    assert _run(cfg, tmp_path, sweep=True) == []
    assert opened == ["train"]  # la val n'est jamais ouverte par le sweep

    finals = _run(cfg, tmp_path / "f", sweep=True, final=True)
    assert len(finals) == 3
    assert all(r["eval"]["split"] == "val" for r in finals)
    assert all(r["train"]["n"] == 24 * FAKE.train_per_class for r in finals)
    configs = [load_config(p) for p in (tmp_path / "f").glob("*mean-orig*/config.yaml")]
    chosen = [c for c in configs if not c.name.endswith("sweep")]
    assert sorted(c.seed for c in chosen) == [0, 1, 2]
    assert {c.optim.lr for c in chosen} == {1e-2} and {c.fit for c in chosen} == {
        "full"
    }


def test_inner_rows_are_disjoint_and_runs_reproducible(fake_data: Path) -> None:
    cfg = _config("optim.epochs=1", "head.name=attn_pos")
    problem = make_problem(cfg, ("orig",), FAKE.num_classes, CPU)
    assert not set(problem.train_rows.tolist()) & set(problem.held_out_rows.tolist())
    (a, loss_a), (b, loss_b) = (train_head(cfg, cfg.optim, problem) for _ in range(2))
    assert loss_a == loss_b
    assert all(
        torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True)
    )


def test_concat_skips_stride_and_saves_predictions(
    fake_data: Path, tmp_path: Path
) -> None:
    (run,) = _run(_config("head.name=concat", "optim.epochs=1"), tmp_path)
    variants = run["eval"]["variants"]
    assert variants["stride"] is None and variants["orig"] is not None
    saved = np.load(next(tmp_path.glob("*/predictions.npz")))
    assert set(saved.files) == {"y", "video_id", "orig", "reverse", "shuffle"}
    assert np.mean(saved["orig"] == saved["y"]) == variants["orig"]["top1"]


def test_order_task_is_refused(fake_data: Path, tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="order"):
        _run(_config("task=order"), tmp_path)
