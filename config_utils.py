from pathlib import Path

import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["__config_dir__"] = str(path.resolve().parent)
    return config


def resolve_config_path(config: dict, relative_path: str) -> str:
    return str(Path(config["__config_dir__"]) / relative_path)
