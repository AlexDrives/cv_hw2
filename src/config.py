from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "experiments.yaml"


def load_all_experiments(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config["experiments"]


def load_experiment(name: str, config_path: Path | None = None) -> dict[str, Any]:
    experiments = load_all_experiments(config_path)
    if name not in experiments:
        available = ", ".join(sorted(experiments))
        raise KeyError(f"Unknown experiment '{name}'. Available: {available}")
    experiment = experiments[name]
    experiment["exp_name"] = name
    return experiment
