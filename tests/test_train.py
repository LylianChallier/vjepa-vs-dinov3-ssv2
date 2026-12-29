"""Étape 6 : la chaîne complète retrouve ce que le générateur factice a mis dans les données."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src import paths
from src.config import ExperimentConfig, OptimConfig, load_config
from src.encoders import ENCODERS
from src.heads import build_head
from src.train import load_data, run, train_and_evaluate
from src.training import DivergenceError, fit, seed_everything

BASELINE = Path(__file__).parent.parent / "configs" / "baseline.yaml"
FAST = ["optim.batch_size=128", "optim.lr=3.0e-3", "optim.weight_decay=1.0e-2"]
CPU = torch.device("cpu")


def _config(*overrides: str) -> ExperimentConfig:
    return load_config(BASELINE, [*FAST, *overrides])


def _train(fake_groups: Path, results: Path, *overrides: str) -> dict:
    run_dir = run(_config(*overrides), results_dir=results, groups_path=fake_groups)
    return json.loads((run_dir / "metrics.json").read_text())


def _pair_acc(metrics: dict, variant: str) -> float:
    return metrics["eval"]["variants"][variant]["pairs"]["G1"]["acc"]


def _to_partner(metrics: dict, variant: str) -> float:
    return metrics["eval"]["variants"][variant]["to_partner"]["G1"]["within_pair"]


def test_mean_pooling_of_frames_is_blind_to_order(
    fake_data: Path, fake_groups: Path, tmp_path: Path
) -> None:
    metrics = _train(fake_groups, tmp_path, "encoder=dinov3", "fit=full")
    assert 0.40 <= _pair_acc(metrics, "orig") <= 0.60
    for variant in ("reverse", "shuffle"):
        assert _to_partner(metrics, variant) == pytest.approx(
            _to_partner(metrics, "orig"), abs=0.01
        )
    # Hors paires, l'apparence suffit.
    assert metrics["eval"]["variants"]["orig"]["groups"]["G4"]["top1"] > 0.95


@pytest.mark.parametrize(
    ("encoder", "head", "epochs"),
    [("dinov3", "halves", 30), ("dinov3", "attn_pos", 8), ("vjepa", "mean", 30)],
)
def test_order_is_used_when_available(
    fake_data: Path,
    fake_groups: Path,
    tmp_path: Path,
    encoder: str,
    head: str,
    epochs: int,
) -> None:
    metrics = _train(
        fake_groups,
        tmp_path,
        f"encoder={encoder}",
        f"head.name={head}",
        f"optim.epochs={epochs}",
        "fit=full",
    )
    assert _pair_acc(metrics, "orig") > 0.95
    assert _to_partner(metrics, "orig") < 0.05
    assert _to_partner(metrics, "reverse") > 0.95


def test_run_files_and_unsupported_variant(
    fake_data: Path, fake_groups: Path, tmp_path: Path
) -> None:
    cfg = _config("head.name=concat", "optim.epochs=1", "fit=full")
    with pytest.warns(UserWarning, match="stride non évaluée"):
        run_dir = run(cfg, results_dir=tmp_path, groups_path=fake_groups)
    assert run_dir.name.startswith(
        "debug-"
    )  # données factices : jamais parmi les résultats
    assert load_config(run_dir / "config.yaml") == cfg
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["run_id"] == run_dir.name
    assert metrics["eval"]["split"] == "val" and metrics["eval"]["n"] == 480
    assert metrics["eval"]["variants"]["stride"] is None

    preds = np.load(run_dir / "preds.npz")
    assert set(preds) == {"video_id", "label", "orig", "reverse", "shuffle"}
    top1 = metrics["eval"]["variants"]["orig"]["top1"]
    assert (preds["orig"] == preds["label"]).mean() == pytest.approx(top1)


def test_inner_fit_never_opens_the_val(
    fake_tree: Path, fake_groups: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "train_only"
    features = root / paths.POOLED / "features" / "vitb"
    features.mkdir(parents=True)
    (features / "train").symlink_to(
        fake_tree / paths.POOLED / "features" / "vitb" / "train"
    )
    (root / "splits").symlink_to(fake_tree / "splits")
    (root / paths.FAKE_MARKER).touch()
    monkeypatch.setenv(paths.ENV_VAR, str(root))

    metrics = _train(fake_groups, tmp_path / "r", "encoder=vjepa", "optim.epochs=1")
    assert metrics["eval"]["split"] == "inner_val"
    assert (metrics["n_train"], metrics["eval"]["n"]) == (24 * 36, 24 * 4)
    with pytest.raises(FileNotFoundError):
        _train(
            fake_groups,
            tmp_path / "full",
            "encoder=vjepa",
            "optim.epochs=1",
            "fit=full",
        )


def test_debug_truncates_clips_and_epochs(
    fake_data: Path, fake_groups: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("src.train.DEBUG_CLIPS", 50)
    run_dir = run(_config(), debug=True, results_dir=tmp_path, groups_path=fake_groups)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["n_train"] == metrics["eval"]["n"] == 50
    assert load_config(run_dir / "config.yaml").optim.epochs == 1


def test_standardizer_ignores_evaluation_rows(fake_data: Path) -> None:
    data = load_data(_config("eval_variants=[orig]"), CPU)
    assert not set(data.train_rows.tolist()) & set(data.eval_rows.tolist())
    x = data.train.get(data.train_rows, "orig")
    assert torch.allclose(data.std.mean, x.mean((0, 1)), atol=1e-5)


def test_same_seed_gives_identical_logits() -> None:
    generator = torch.Generator().manual_seed(0)
    x, y = torch.randn(64, 16, 8, generator=generator), torch.arange(64) % 4
    times = ENCODERS["dinov3"].times("orig")
    optim = OptimConfig(epochs=2, batch_size=16, lr=1e-3, weight_decay=0.0)

    def logits(seed: int) -> torch.Tensor:
        seed_everything(seed)
        head = build_head("attn_pos", 8, 16, 4, hidden=16)  # dropout compris
        fit(head, lambda idx: (x[idx], y[idx]), len(x), times, optim, seed)
        return head.eval()(x, times).detach()

    assert torch.equal(logits(0), logits(0))
    assert not torch.equal(logits(0), logits(1))


def test_divergence_is_reported() -> None:
    x, y = torch.full((8, 16, 4), float("nan")), torch.zeros(8, dtype=torch.long)
    optim = OptimConfig(epochs=1, batch_size=4, lr=1e-3, weight_decay=0.0)
    head = build_head("mean", 4, 16, 2)
    with pytest.raises(DivergenceError, match="epoch 1"):
        fit(
            head,
            lambda idx: (x[idx], y[idx]),
            8,
            ENCODERS["dinov3"].times("orig"),
            optim,
            0,
        )


def test_order_task_is_not_silently_accepted(
    fake_data: Path, fake_groups: Path
) -> None:
    cfg = _config("task=order", "eval_variants=[orig]")
    with pytest.raises(NotImplementedError, match="étape 9"):
        train_and_evaluate(cfg, load_data(cfg, CPU), {}, 24)
