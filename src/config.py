"""Configuration d'une expérience : dataclasses strictes, lecture YAML, surcharges `--set`."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, get_args, get_origin, get_type_hints

import yaml

Task = Literal["classification", "order"]
EncoderName = Literal["dinov3", "dinov3_cls", "vjepa_img", "vjepa"]
Size = Literal["vitb", "vitl"]
HeadSize = Literal["default", "small", "medium", "large"]
Fit = Literal["inner", "full"]
Variant = Literal["orig", "reverse", "shuffle", "stride"]


class ConfigError(ValueError):
    """Config invalide : clé inconnue ou manquante, type ou valeur incorrects."""


@dataclass(frozen=True)
class HeadConfig:
    name: str
    size: HeadSize


@dataclass(frozen=True)
class InnerSplitConfig:
    fraction: float
    seed: int

    def __post_init__(self) -> None:
        if not 0 < self.fraction < 1:
            raise ConfigError(
                f"inner_split.fraction doit être dans ]0, 1[ : {self.fraction}"
            )


@dataclass(frozen=True)
class OptimConfig:
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1:
            raise ConfigError("optim.epochs et optim.batch_size doivent être >= 1")
        if self.lr <= 0 or self.weight_decay < 0:
            raise ConfigError("optim.lr doit être > 0 et optim.weight_decay >= 0")


@dataclass(frozen=True)
class SweepConfig:
    lr: tuple[float, ...]
    weight_decay: tuple[float, ...]


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    task: Task
    encoder: EncoderName
    size: Size
    head: HeadConfig
    fit: Fit
    train_variant: Variant
    eval_variants: tuple[Variant, ...]
    seed: int
    inner_split: InnerSplitConfig
    optim: OptimConfig
    sweep: SweepConfig
    final_seeds: tuple[int, ...]


def _convert(expected: Any, value: Any, path: str) -> Any:
    """Vérifie `value` contre l'annotation `expected` et construit les dataclasses imbriquées."""
    if is_dataclass(expected):
        return _build(expected, value, path)
    if get_origin(expected) is Literal:
        if value not in get_args(expected):
            raise ConfigError(f"{path} : {value!r} n'est pas dans {get_args(expected)}")
        return value
    if get_origin(expected) is tuple:
        if not isinstance(value, list):
            raise ConfigError(f"{path} : liste attendue, reçu {value!r}")
        item_type = get_args(expected)[0]
        return tuple(
            _convert(item_type, v, f"{path}[{i}]") for i, v in enumerate(value)
        )
    # bool est une sous-classe de int : à refuser explicitement.
    if expected is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, expected) or isinstance(value, bool):
        hint = " (en YAML, écrire 1.0e-3 et non 1e-3)" if expected is float else ""
        raise ConfigError(f"{path} : {expected.__name__} attendu, reçu {value!r}{hint}")
    return value


def _build(cls: type, data: Any, path: str = "") -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{path or 'config'} : dictionnaire attendu, reçu {data!r}")
    prefix = f"{path}." if path else ""
    names = [f.name for f in fields(cls)]
    if unknown := [k for k in data if k not in names]:
        raise ConfigError(f"clés inconnues : {[f'{prefix}{k}' for k in unknown]}")
    if missing := [n for n in names if n not in data]:
        raise ConfigError(f"clés manquantes : {[f'{prefix}{n}' for n in missing]}")
    types = get_type_hints(cls)
    return cls(**{n: _convert(types[n], data[n], f"{prefix}{n}") for n in names})


def _apply_override(raw: dict[str, Any], override: str) -> None:
    """Applique `a.b=valeur` ; la valeur est lue comme du YAML."""
    key, sep, text = override.partition("=")
    if not sep:
        raise ConfigError(f"surcharge invalide, attendu clé=valeur : {override!r}")
    *parents, leaf = key.split(".")
    node: Any = raw
    for part in parents:
        node = node.get(part) if isinstance(node, dict) else None
    if not isinstance(node, dict) or leaf not in node:
        raise ConfigError(f"surcharge d'une clé inconnue : {key!r}")
    node[leaf] = yaml.safe_load(text)


def load_config(path: Path | str, overrides: Sequence[str] = ()) -> ExperimentConfig:
    """Lit un YAML, applique les surcharges `clé=valeur` et valide le tout."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} : dictionnaire YAML attendu")
    for override in overrides:
        _apply_override(raw, override)
    return _build(ExperimentConfig, raw)


def dump_config(cfg: ExperimentConfig) -> str:
    """Config résolue en YAML, relisible par `load_config`."""

    def to_plain(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: to_plain(v) for k, v in value.items()}
        return [to_plain(v) for v in value] if isinstance(value, tuple) else value

    return yaml.safe_dump(to_plain(asdict(cfg)), sort_keys=False, allow_unicode=True)
