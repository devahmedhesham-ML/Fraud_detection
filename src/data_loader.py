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
import yaml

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


# --- Config from YAML --------------------------------------------------------
def load_config(config_path: str = "../config.yaml") -> dict:
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

config = load_config(Path(__file__).parent.parent / "config.yaml")
DATA_DIR = Path(config["DATA_DIR"])
FILE_PATH = Path(config["FILE_PATH"])
REQUIRED_COLUMNS = config["REQUIRED_COLUMNS"]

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
    assert df['Reference'].notna().all(), f"{name}: 'Reference' column contains NaN(Empty) values"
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
    bl_df = load_and_validate(FILE_PATH, REQUIRED_COLUMNS, "BL.xlsx")

