import yaml
from pathlib import Path
from src.data_loader import load_and_validate
import pandas as pd
import logging
import sys
import re
from src.feature_engineering import (
    drop_all_nan_or_constant_cols,
    drop_duplicate_columns,
    add_all_cat_features,
)
# =========================
# 1. CONFIG LOADING
# =========================

# Load config.yaml
def load_config(config_path: str = "config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

# =========================
# 2. LOGGER SETUP
# =========================

# If you have a logger in src.utils:
try:
    from src.utils import get_logger
    logger = get_logger(__name__)
except Exception:
    import logging
import sys
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =========================
# 3. PATHS AND CONFIGURATION
# =========================

config = load_config(Path(__file__).parent / "config.yaml")
DATA_DIR = Path(config["DATA_DIR"])
if len(sys.argv) > 1:
    file_path = Path(sys.argv[1])
elif "FILE_PATH" in config:
    file_path = Path(config["FILE_PATH"])
else:
    file_path = Path(input("Enter the path to the Excel file: "))

BL_PATH = file_path
REQUIRED_COLUMNS = config["REQUIRED_COLUMNS"]

# =========================
# 4. DATA LOADING
# =========================

logger.info("Loading Excel datasets from %s", DATA_DIR.resolve())
df = load_and_validate(BL_PATH, REQUIRED_COLUMNS, "BL.xlsx")

# =========================
# 5. DATA PROCESSING
# =========================
df = df.rename(columns={'Column1': 'Purchase Amount'})
logger.info("Renamed 'Column1' to 'Purchase Amount' in combined_df.")

if "DROP_COLUMNS" in config:
    df = df.drop(columns=config["DROP_COLUMNS"], errors="ignore")
    logger.info(f"Dropped columns: {config['DROP_COLUMNS']}")

df = drop_all_nan_or_constant_cols(df)
df = drop_duplicate_columns(df)
logger.info("Applied feature engineering functions to dataframe.")


