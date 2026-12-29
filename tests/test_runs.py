import json
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

from src.config import load_config
from src.runs import DirtyTreeError, finish_run, start_run

BASELINE = Path(__file__).parent.parent / "configs" / "baseline.yaml"
NOW = datetime(2026, 1, 2, 3, 4, 5)


def _git(repo: Path, *args: str) -> str:
    identity = [
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.com",
        "-c",
        "commit.gpgsign=false",
    ]
    cmd = ["git", *identity, *args]
    return subprocess.run(
        cmd, cwd=repo, check=True, capture_output=True, text=True, timeout=10
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q")
    (path / "code.py").write_text("x = 1\n")
    _git(path, "add", "code.py")
    _git(path, "commit", "-q", "-m", "init")
    return path


def test_run_directory_content(repo: Path, tmp_path: Path) -> None:
    cfg = load_config(BASELINE, ["seed=2"])
    run_dir = start_run(cfg, results_dir=tmp_path / "results", repo=repo, now=NOW)
    assert run_dir.name == "baseline-dinov3-vitb-mean-orig-s2-20260102-030405"
    assert (run_dir / "git_hash.txt").read_text().strip() == _git(
        repo, "rev-parse", "HEAD"
    )
    assert load_config(run_dir / "config.yaml") == cfg

    finish_run(run_dir, {"top1": 0.5})
    assert json.loads((run_dir / "metrics.json").read_text()) == {"top1": 0.5}
    with pytest.raises(FileExistsError):
        finish_run(run_dir, {"top1": 0.9})


def test_existing_run_is_never_overwritten(repo: Path, tmp_path: Path) -> None:
    cfg = load_config(BASELINE)
    start_run(cfg, results_dir=tmp_path / "results", repo=repo, now=NOW)
    with pytest.raises(FileExistsError):
        start_run(cfg, results_dir=tmp_path / "results", repo=repo, now=NOW)


def test_dirty_tree_is_refused_except_in_debug(repo: Path, tmp_path: Path) -> None:
    cfg, results = load_config(BASELINE), tmp_path / "results"
    (repo / "untracked.txt").write_text("sans effet")
    (repo / "code.py").write_text("x = 2\n")
    with pytest.raises(DirtyTreeError, match="code.py"):
        start_run(cfg, results_dir=results, repo=repo, now=NOW)
    assert not results.exists()

    run_dir = start_run(cfg, debug=True, results_dir=results, repo=repo, now=NOW)
    assert run_dir.name.startswith("debug-")
    assert (run_dir / "git_hash.txt").read_text().strip().endswith("-dirty")


def test_nan_metrics_are_refused(repo: Path, tmp_path: Path) -> None:
    run_dir = start_run(
        load_config(BASELINE), results_dir=tmp_path / "r", repo=repo, now=NOW
    )
    with pytest.raises(ValueError):
        finish_run(run_dir, {"top1": float("nan")})
    assert not (run_dir / "metrics.json").exists()


def test_head_size_is_in_the_run_name(repo: Path, tmp_path: Path) -> None:
    cfg = load_config(BASELINE, ["head.name=mlp", "head.size=small"])
    run_dir = start_run(cfg, results_dir=tmp_path / "r", repo=repo, now=NOW)
    assert run_dir.name == "baseline-dinov3-vitb-mlp_small-orig-s0-20260102-030405"
