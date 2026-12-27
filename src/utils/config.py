"""Config helpers shared by the models and the training scripts: unknown keys are an error, never ignored."""

from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import yaml


class DictConfig:
    """Mixin for the config dataclasses, which map 1:1 to a YAML section."""

    @classmethod
    def from_dict(cls, d: dict) -> "DictConfig":
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)


def load_train_config(path: Path, defaults: dict[str, Any]) -> tuple[dict, dict]:
    """(whole YAML, its `train:` section on top of `defaults`)."""
    cfg = yaml.safe_load(path.read_text())
    train = {**defaults, **cfg.get("train", {})}
    unknown = set(train) - set(defaults)
    if unknown:
        raise ValueError(f"unknown train keys in {path}: {sorted(unknown)}")
    return cfg, train
