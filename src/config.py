from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def project_path(*parts: str | Path) -> Path:
    if not parts:
        return PROJECT_ROOT
    return PROJECT_ROOT.joinpath(*(str(part) for part in parts))


def _coerce_path(value: str | Path | None, *, base: Path) -> Path:
    if value is None:
        return base
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return path


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    file_path: Optional[Path]
    required_columns: list[str]
    cols_to_drop: list[str]
    issuer_name_to_iso2: dict[str, str]
    low_thresh: float
    high_thresh: float
    log_level: str
    log_format: str
    log_datefmt: str
    model_dir: Path
    raw: dict[str, Any]


@lru_cache(maxsize=1)
def load_raw_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    cfg = load_raw_config()

    data_dir = _coerce_path(cfg.get("DATA_DIR", "data"), base=PROJECT_ROOT)
    file_path_value = cfg.get("FILE_PATH")
    file_path = _coerce_path(file_path_value, base=PROJECT_ROOT) if file_path_value else None
    required_columns = list(cfg.get("REQUIRED_COLUMNS") or [])
    cols_to_drop = list(cfg.get("COLS_TO_DROP") or [])
    issuer_name_to_iso2 = dict(cfg.get("ISSUER_NAME_TO_ISO2") or {})
    low_thresh = float(cfg.get("LOW_THRESH", 0.0018))
    high_thresh = float(cfg.get("HIGH_THRESH", 0.99))
    log_level = str(cfg.get("LOG_LEVEL", "INFO"))
    log_format = str(cfg.get("LOG_FORMAT", "[%(asctime)s] [%(levelname)s] %(name)s - %(message)s"))
    log_datefmt = str(cfg.get("LOG_DATEFMT", "%Y-%m-%d %H:%M:%S"))
    model_dir = _coerce_path(cfg.get("MODEL_DIR", "model"), base=PROJECT_ROOT)

    return Settings(
        data_dir=data_dir,
        file_path=file_path,
        required_columns=required_columns,
        cols_to_drop=cols_to_drop,
        issuer_name_to_iso2=issuer_name_to_iso2,
        low_thresh=low_thresh,
        high_thresh=high_thresh,
        log_level=log_level,
        log_format=log_format,
        log_datefmt=log_datefmt,
        model_dir=model_dir,
        raw=cfg,
    )


def reload_settings() -> Settings:
    load_raw_config.cache_clear()
    get_settings.cache_clear()
    return get_settings()


__all__ = [
    "CONFIG_PATH",
    "PROJECT_ROOT",
    "Settings",
    "get_settings",
    "load_raw_config",
    "project_path",
    "reload_settings",
]
