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
DATA_DIR = Path("data")
BL_PATH = DATA_DIR / "BL.xlsx"
WL_PATH = DATA_DIR / "WHITELIST.xlsx"

REQUIRED_COLUMNS = [
    "Acquirer",
    "Auth Code",
    "Auth Message",
    "Auth Status",
    "Column1",
    "Customer Country",
    "Customer Email",
    "Customer IP",
    "Customer Name",
    "Description",
    "ECI",
    "Expiry Month",
    "Expiry Year",
    "First",
    "Issuer Country",
    "Issuer Name",
    "MPI Status",
    "Merchant ID",
    "Mode",
    "Payment Description",
    "Payment Method",
    "Previous",
    "Profile ID",
    "Profile Name",
    "Reference",
    "Timestamp",
    "UTC"
]

# --- Main -----------------------------------------------------------------

def load_and_validate(path: Path, required: list[str], name: str) -> pd.DataFrame:
    """
    Loads an Excel file, validates required columns, and logs head.
    Returns the DataFrame.
    """
    df = load_excel(path)
    missing = validate_required_columns(df, required, name)
    log_head(df, name)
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

def log_head(df: pd.DataFrame, name: str, n: int = 5) -> None:
    """Log the first rows at DEBUG to avoid noisy stdout."""
    try:
        head_str = df.head(n).to_string(index=False)
        logger.debug("%s head (n=%d):\n%s", name, n, head_str)
    except Exception:  # why: defensive—some dtypes can be tricky to stringify
        logger.debug("%s head (n=%d) available but could not stringify", name, n)


# --- Execution ---------------------------------------------------------------
if __name__ == "__main__":
    logger.info("Loading Excel datasets from %s", DATA_DIR.resolve())

    bl_df = load_excel(BL_PATH)
    wl_df = load_excel(WL_PATH)

    log_head(bl_df, "BL.xlsx")
    log_head(wl_df, "WHITELIST.xlsx")

    # Schema validation (report separately for each file)
    missing_bl = validate_required_columns(bl_df, REQUIRED_COLUMNS, "BL.xlsx")
    missing_wl = validate_required_columns(wl_df, REQUIRED_COLUMNS, "WHITELIST.xlsx")

    if not missing_bl and not missing_wl:
        logger.info("Schema check passed for both Excel files")
    else:
        logger.warning("Schema check found issues; see warnings above for details")

    # Add is_fraud column: BL.xlsx = 1, WHITELIST.xlsx = 0
    bl_df["is_fraud"] = 1
    wl_df["is_fraud"] = 0

    # Combine BL and WHITELIST dataframes
    combined_df = pd.concat([bl_df, wl_df], ignore_index=True)
    log_head(combined_df, "Combined BL + WHITELIST")
    logger.info("Combined dataframe shape: %s", combined_df.shape)
