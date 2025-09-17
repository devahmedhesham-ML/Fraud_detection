import yaml
from pathlib import Path
from src.data_loader import load_and_validate
import pandas as pd
import logging
import sys
from src.feature_engineering import run_feature_engineering
from src.model import FraudModel, batch_run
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
df = load_and_validate(BL_PATH, REQUIRED_COLUMNS)

# =========================
# 5. DATA PROCESSING
# =========================

df_fe, ids = run_feature_engineering(df)
assert len(df_fe) == len(df), "Feature engineered DataFrame length mismatch with input DataFrame."
fe_output_path = Path(__file__).parent / "feature_engineered_output.csv"
df_fe.to_csv(fe_output_path, index=False)
logger.info("Feature engineered data saved to %s", fe_output_path.resolve())
# =========================
# 6. SCORING
# =========================
# Prepare feature names for model (exclude Reference, is_fraud)
ignore_cols = ["Reference", "is_fraud"]
feature_names = [c for c in df_fe.columns if c not in ignore_cols]

MODEL_DIR = Path(__file__).parent / "model"
MODEL_JSON = Path(__file__).parent / "model/xgb_model.json"
model = FraudModel(MODEL_JSON, feature_names)


scores_df = batch_run(df_fe, model)
df = df.merge(scores_df, on="Reference", how="left")

# Count risk levels based on fraud_proba thresholds
low_thresh = 0.01
high_thresh = config.get("HIGH_THRESH", 0.990)
if "fraud_proba" in df.columns:
    risk_level = (
        pd.cut(df["fraud_proba"],
               bins=[-float('inf'), low_thresh, high_thresh, float('inf')],
               labels=["Low", "Medium", "High"])
    )
    low_count = (risk_level == "Low").sum()
    medium_count = (risk_level == "Medium").sum()
    high_count = (risk_level == "High").sum()
    total = len(df)
    low_pct = low_count / total * 100 if total else 0
    medium_pct = medium_count / total * 100 if total else 0   
    high_pct = high_count / total * 100 if total else 0
    logger.info(f"Low risk count: {low_count} ({low_pct:.2f}%)")
    logger.info(f"Medium risk count: {medium_count} ({medium_pct:.2f}%)")
    logger.info(f"High risk count: {high_count} ({high_pct:.2f}%)")
    df["risk_flag"] = risk_level
    output_path = Path(__file__).parent / "scored_output.csv"
    df.to_csv(output_path, index=False)
    logger.info("Scored data saved to %s", output_path.resolve())

else:
    logger.warning("'fraud_proba' column not found in DataFrame. Risk level counts not computed.")





