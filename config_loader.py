from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.yaml"


def load_config() -> Dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    def resolve_path(value: str) -> str:
        path = Path(value)
        return str((BASE_DIR / path).resolve()) if not path.is_absolute() else str(path)

    config["models"]["embedding_model_path"] = resolve_path(config["models"]["embedding_model_path"])
    config["models"]["llm_model_path"] = resolve_path(config["models"]["llm_model_path"])
    config["index"]["faiss_index_path"] = resolve_path(config["index"]["faiss_index_path"])
    config["index"]["meta_path"] = resolve_path(config["index"]["meta_path"])
    config["index"]["synonyms_path"] = resolve_path(config["index"]["synonyms_path"])
    return config
