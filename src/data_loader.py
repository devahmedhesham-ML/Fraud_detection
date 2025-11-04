# file: src/data_loader.py  
"""
SECTION: Excel loading & schema validation
- Loads BL.xlsx and WHITELIST.xlsx.
- Validates presence of required columns per dataset.
- Logs dataset heads (debug) and basic stats (info).

Note: This logic belongs in `src/data_loader.py`. If schema rules expand,
consider extracting validation into `src/schema.py` later.
"""

from __future__ import annotations


from pathlib import Path
import logging
import pandas as pd

from src.config import get_settings

# --- Logging -----------------------------------------------------------------
# Prefer centralized logger from utils; fallback to basicConfig in notebooks.
try:  # why: keep snippet runnable even if utils isn't wired yet
    from src.utils import get_logger  # type: ignore
    logger = get_logger(__name__)
except Exception:  # pragma: no cover
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger = logging.getLogger(__name__)


# --- Config ------------------------------------------------------------------
settings = get_settings()
DATA_DIR = settings.data_dir
FILE_PATH = settings.file_path
REQUIRED_COLUMNS = settings.required_columns


# --- Main -----------------------------------------------------------------

def load_and_validate(path: Path, required: list[str], name: str = None) -> pd.DataFrame:
    """
    Loads an Excel file, validates required columns, and logs head.
    Returns the DataFrame.
    If 'name' is not provided, uses the file name from 'path'.
    """
    if name is None:
        name = path.name
    df = load_excel(path)
    missing = validate_required_columns(df, required, name)
    if missing:
        logger.warning("%s: missing columns: %s", name, missing)
    return df

# --- Helpers -----------------------------------------------------------------

def load_excel(path: Path) -> pd.DataFrame:
    """Load an Excel file with minimal normalization.
    Raises with context on failure. Strips column whitespace.
    """
    try:
        df = pd.read_excel(path)
    except FileNotFoundError as exc:
        logger.error("Excel file not found: %s", path)
        raise
    except Exception as exc:  # why: surface root cause with stack
        logger.exception("Failed to read Excel: %s", path)
        raise

    # Normalize headers
    df.columns = [str(c).strip() for c in df.columns]
    return df

def validate_required_columns(df: pd.DataFrame, required: list[str], name: str) -> list[str]:
    """Return missing required columns and log a warning if any are missing.
    Raises ValueError if any required columns are missing.
    """
    missing = [c for c in required if c not in df.columns]
    if missing:
        logger.error("%s missing required columns: %s", name, missing)
        raise ValueError(f"{name} missing required columns: {missing}")
    else:
        logger.info("%s: all required columns present", name)
    return missing

# --- Execution ---------------------------------------------------------------
if __name__ == "__main__":
    logger.info("Loading Excel datasets from %s", DATA_DIR.resolve())
    if FILE_PATH is None:
        raise ValueError("FILE_PATH is not configured in config.yaml.")
    bl_df = load_and_validate(FILE_PATH, REQUIRED_COLUMNS, "BL.xlsx")


