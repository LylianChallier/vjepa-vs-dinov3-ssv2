from pathlib import Path

import pytest

from src.config import ConfigError, dump_config, load_config

BASELINE = Path(__file__).parent.parent / "configs" / "baseline.yaml"


def test_baseline_loads() -> None:
    cfg = load_config(BASELINE)
    assert cfg.optim.lr == 1e-3
    assert cfg.sweep.lr == (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
    assert cfg.eval_variants == ("orig", "reverse", "shuffle", "stride")


def test_overrides_are_applied() -> None:
    cfg = load_config(
        BASELINE, ["optim.lr=3.0e-3", "encoder=vjepa", "eval_variants=[orig]"]
    )
    assert cfg.optim.lr == 3e-3
    assert cfg.encoder == "vjepa"
    assert cfg.eval_variants == ("orig",)


def test_int_is_accepted_for_float() -> None:
    lr = load_config(BASELINE, ["optim.lr=1"]).optim.lr
    assert lr == 1.0 and isinstance(lr, float)


@pytest.mark.parametrize(
    "override",
    [
        "optim.lr=1e-3",  # PyYAML le lit comme une chaîne
        "optim.lr=-1.0",
        "optim.epochs=true",
        "optim.epochs=1.5",
        "optim.epochs=0",
        "optim.momentum=0.9",
        "optimizer.lr=0.1",
        "encoder.name=dinov3",
        "encoder=resnet",
        "eval_variants=[orig, mirror]",
        "eval_variants=orig",
        "inner_split.fraction=1.0",
        "head=mean",
        "seed",
    ],
)
def test_invalid_override_is_rejected(override: str) -> None:
    with pytest.raises(ConfigError):
        load_config(BASELINE, [override])


def test_string_lr_error_explains_the_fix() -> None:
    with pytest.raises(ConfigError, match=r"1\.0e-3"):
        load_config(BASELINE, ["optim.lr=1e-3"])


@pytest.mark.parametrize("extra", ["lerning_rate: 0.1\n", ""])
def test_unknown_or_missing_key_in_file(tmp_path: Path, extra: str) -> None:
    text = BASELINE.read_text(encoding="utf-8")
    path = tmp_path / "bad.yaml"
    path.write_text(
        text + extra if extra else text.replace("seed: 0\n", "", 1), encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="inconnues" if extra else "manquantes"):
        load_config(path)


def test_dump_round_trip(tmp_path: Path) -> None:
    cfg = load_config(BASELINE, ["optim.lr=1.0e-5"])
    path = tmp_path / "config.yaml"
    path.write_text(dump_config(cfg), encoding="utf-8")
    assert load_config(path) == cfg
