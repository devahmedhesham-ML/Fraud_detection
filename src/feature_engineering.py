from pathlib import Path

import json
import logging
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.config import get_settings, project_path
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


settings = get_settings()
ASSET_DIR = project_path("feature_engineering_cross_data")

with (ASSET_DIR / "feature_contract_full_data.json").open("r", encoding="utf-8") as fh:
    FEATURES = json.load(fh)

with (ASSET_DIR / "amount_stats_full_data.json").open("r", encoding="utf-8") as fh:
    AMT_STATS = json.load(fh)

CAT_SPECS_PATH = ASSET_DIR / "cat_specs_full_data.json"

ISSUER_NAME_TO_ISO2 = settings.issuer_name_to_iso2

# ---------------------------------------------------------------------------
# Status Normalization (KSA Noon-style)
# ---------------------------------------------------------------------------
def noon_formatter(df: pd.DataFrame,
                   mpi_col: str = "MPI Status",
                   auth_col: str = "Auth Status",
                   issuer_col: str = "Issuer Country") -> pd.DataFrame:
    """
    In-place normalization:
      - ECI: unchanged
      - MPI Status -> {'Attempted','Authenticated','Rejected','Unknown'}
      - Auth Status -> {'A','C','D','E'}
      - Issuer Country -> ISO-2 codes (e.g., 'EG','US'); keeps existing 2-letter codes
    Returns the same DataFrame (but modified in-place).
    """

    # --- MPI Status ---
    if mpi_col in df.columns:
        def norm_mpi(val):
            if pd.isna(val):
                return "Unknown"
            s = str(val).strip()
            su = s.upper()
            if s in {"Attempted", "Authenticated", "Rejected", "Unknown"}:
                return s
            if "AUTHENTICAT" in su:
                return "Authenticated"
            if "ENROLL" in su or "INITIAT" in su or "3DS" in su:
                return "Attempted"
            if "REJECT" in su or "FAIL" in su or "CANCEL" in su:
                return "Rejected"
            if "CAPTURED" in su or "REFUND" in su or "PARTIALLY_REFUNDED" in su:
                return "Unknown"
            return "Unknown"
        df[mpi_col] = df[mpi_col].map(norm_mpi)

    # --- Auth Status ---
    if auth_col in df.columns:
        def norm_auth(val):
            if pd.isna(val):
                return np.nan
            s = str(val).strip()
            su = s.upper()
            if su in {"A", "C", "D", "E"}:
                return su
            if "PAID" in su or "APPROV" in su or "CAPTURED" in su:
                return "A"
            if "DECLIN" in su or "REJECT" in su or "DENIED" in su:
                return "D"
            if "CANCEL" in su or "VOID" in su:
                return "C"
            if "REFUND" in su or "PEND" in su or "ERROR" in su or "FAIL" in su:
                return "E"
            return np.nan
        df[auth_col] = df[auth_col].map(norm_auth)

    # --- Issuer Country -> ISO-2 ---
    if issuer_col in df.columns:
        def norm_issuer(v):
            if pd.isna(v):
                return np.nan
            s = str(v).strip()
            # If already looks like a 2-letter code, keep it uppercased
            if len(s) == 2 and s.isalpha():
                return s.upper()
            # Map known names/long-forms to ISO-2; if unknown, keep original
            return ISSUER_NAME_TO_ISO2.get(s, s)
        df[issuer_col] = df[issuer_col].map(norm_issuer)

    return df  # modified in-place


def _normalize_status_columns_if_needed(
    df: pd.DataFrame,
    *,
    mpi_col: str = "MPI Status",
    auth_col: str = "Auth Status",
) -> pd.DataFrame:
    """
    Checks whether `mpi_col` and `auth_col` contain only expected values. If not, apply
    `noon_formatter` in-place and log the before/after distinct values. Returns the df.
    """
    expected_mpi = {"Attempted", "Authenticated", "Rejected", "Unknown"}
    expected_auth = {"A", "C", "D", "E"}

    needs_norm = False
    before = {}

    if mpi_col in df.columns:
        mpi_vals = set(map(str, pd.Series(df[mpi_col]).dropna().astype(str).str.strip()))
        before[mpi_col] = sorted(list(mpi_vals))
        if not mpi_vals.issubset(expected_mpi):
            needs_norm = True

    if auth_col in df.columns:
        # Note: leave NaN as-is; compare only non-null upper-cased values
        auth_vals = set(pd.Series(df[auth_col]).dropna().astype(str).str.strip().str.upper())
        before[auth_col] = sorted(list(auth_vals))
        if not auth_vals.issubset(expected_auth):
            needs_norm = True

    if needs_norm:
        logger.info("Normalizing status columns using noon_formatter (before values: %s)", before)
        noon_formatter(df, mpi_col=mpi_col, auth_col=auth_col)
        after = {}
        if mpi_col in df.columns:
            after[mpi_col] = sorted(list(set(pd.Series(df[mpi_col]).dropna().astype(str))))
        if auth_col in df.columns:
            after[auth_col] = sorted(list(set(pd.Series(df[auth_col]).dropna().astype(str))))
        logger.info("After normalization values: %s", after)
    else:
        logger.info("Status columns already standardized; skipping normalization.")

    return df

# Main pipeline function
def run_feature_engineering(df):
    """
    Runs all feature engineering and cleaning steps on the input DataFrame.
    Returns the transformed DataFrame.
    """

    logger.info("Starting feature engineering pipeline.")

    # Step 0: ensure status columns are standardized
    df = _normalize_status_columns_if_needed(df)
    if 'Column1' in df.columns:
        logger.info("Renaming 'Column1' to 'Purchase Amount'.")
        df = df.rename(columns={'Column1': 'Purchase Amount'})

    logger.info("Step 1: Cleaning columns (drop NaN, constant, duplicate).")
    df = clean_columns(df)

    logger.info("Step 2: Creating is_OTPed feature if 'ECI' exists.")
    if 'ECI' in df.columns:
        df = create_is_OTPed(df)

    logger.info("Step 3: Adding purchase amount features if columns exist.")
    if 'Purchase Amount' in df.columns and 'Customer Name' in df.columns:
        df = add_purchase_amount_features(df, AMT_STATS["mean"], AMT_STATS["std"])

    logger.info("Step 4: Adding hourly activity features if columns exist.")
    if 'Timestamp' in df.columns and 'Customer Email' in df.columns and 'Customer IP' in df.columns and 'Payment Description' in df.columns:
        df = add_ips_per_user_per_hour(df)

    # 5. One-hot encode status columns (currently commented out)
    # logger.info("Step 5: One-hot encoding status columns.")
    # df = one_hot_encode_status(df, columns=['MPI Status', 'Auth Status'])

    logger.info("Loading categorical feature specs.")
    SPECS = load_cat_specs(CAT_SPECS_PATH)

    logger.info("Step 6: Creating raw input features (BIN, email_domain) if columns exist.")
    if "Payment Description" in df.columns:
        logger.info("Extracting BIN from 'Payment Description'.")
        df["BIN"] = df["Payment Description"].apply(extract_bin)
    if "Customer Email" in df.columns:
        logger.info("Extracting email domain from 'Customer Email'.")
        df["email_domain"] = df["Customer Email"].str.split("@").str[-1]

    logger.info("Step 7: Applying categorical feature specs.")
    df = apply_cat_feature_spec(
        df, SPECS["Issuer Country"], equality_pair_col="Customer Country"
    )
    df = apply_cat_feature_spec(
        df, SPECS["BIN"]
    )
    df = apply_cat_feature_spec(df, SPECS["email_domain"])
    df = apply_cat_feature_spec(df, SPECS["MPI Status"])
    df = apply_cat_feature_spec(df, SPECS["Auth Status"])

    logger.info("Step 8: Final clean and column filtering.")
    ids = df[["Reference"]].copy() if "Reference" in df.columns else None

    missing = sorted(set(FEATURES) - set(df.columns))
    extras  = sorted(set(df.columns) - set(FEATURES))
    logger.info(f"Missing columns: {missing}")
    logger.info(f"Extras to be dropped: {extras}")
    items = FEATURES + ["Reference"] if "Reference" in df.columns else FEATURES
    df = df.filter(items=items)
    df = df.reindex(columns=items)
    logger.info("Feature engineering pipeline complete.")


    return df , ids



def drop_all_nan_or_constant_cols(df):
    # Columns where all values are NaN
    all_nan_cols = df.columns[df.isna().all()].tolist()
    # Columns with only one unique value (constant)
    constant_cols = [col for col in df.columns if df[col].nunique(dropna=False) == 1]
    # Union of both sets
    drop_cols = list(set(all_nan_cols + constant_cols))
    logger.info(f"Columns with all NaN: {all_nan_cols}")
    logger.info(f"Columns with constant value: {constant_cols}")
    logger.info(f"Columns to drop: {drop_cols}")
    if 'Customer Phone' in df.columns:
        drop_cols.append('Customer Phone')
        logger.info("Dropping 'Customer Phone' column as well.")
    if 'RRN' in df.columns:
        drop_cols.append('RRN')
        logger.info("Dropping 'RRN' column as well.")
    if 'Customer Country' in df.columns and 'Customer Country' in drop_cols:
        drop_cols.remove('Customer Country')
        logger.info("Keeping 'Customer Country' column.")
    return df.drop(columns=drop_cols)

def drop_duplicate_columns(df):
    """
    Drops duplicate columns in the DataFrame, keeping the first occurrence.
    Logs the dropped columns.
    Returns the modified DataFrame.
    """
    cols = df.columns
    to_drop = set()
    for i in range(len(cols)):
        for j in range(i+1, len(cols)):
            if cols[j] not in to_drop and df[cols[i]].equals(df[cols[j]]):
                to_drop.add(cols[j])
    dropped = list(to_drop)
    if dropped:
        logger.info(f"Dropping duplicate columns: {dropped}")
    return df.drop(columns=dropped)

def clean_columns(df):
    """
    Applies drop_all_nan_or_constant_cols and drop_duplicate_columns sequentially.
    Returns the cleaned DataFrame.
    """
    logger.info("Cleaning: Dropping all-NaN and constant columns.")
    df = drop_all_nan_or_constant_cols(df)
    logger.info("Cleaning: Dropping duplicate columns.")
    df = drop_duplicate_columns(df)
    return df


def create_is_OTPed(df):
    """
    Adds 'is_OTped' column to df based on 'ECI' values.
    Sets is_OTped=1 if ECI is 2.0 or 5.0, else 0.
    Drops the 'ECI' column after creation.
    """
    logger.info("Creating 'is_OTPed' feature from 'ECI'.")
    df = df.copy()
    df['is_OTPed'] = df['ECI'].apply(lambda x: 1 if x in [2.0, 5.0] else 0)
    df = df.drop(columns=['ECI'])
    return df

def add_purchase_amount_features(df,mean, std):
    """
    Adds log and z-score normalized purchase amount features to the dataframe.
    - log_purchase_amount: log1p of 'Purchase Amount'
    - zscore_purchase_amount: z-score per customer (Customer Name)
    """
    logger.info("Adding log and z-score purchase amount features.")
    a = df['Purchase Amount'].astype(float)
    df["log_purchase_amount"]  = np.log1p(a)
    df["zscore_purchase_amount"] = (a - mean) / (std if std != 0 else 1.0)
    return df

def add_ips_per_user_per_hour(df):
    """
    Adds 'Transaction Hour' and 'IPs_per_user_per_hour' columns to the dataframe.
    - 'Transaction Hour': floored hour from 'Timestamp'
    - 'IPs_per_user_per_hour': count of unique IPs per user per hour
    """
    logger.info("Adding hourly activity features: 'Transaction Hour', 'IPs_per_user_per_hour', 'Payment_Descriptions_per_user_per_hour'.")
    df = df.copy()
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df['Transaction Hour'] = df['Timestamp'].dt.floor('H')
    df['IPs_per_user_per_hour'] = (
        df.groupby(['Customer Email', 'Transaction Hour'])['Customer IP']
            .transform('nunique')
    )
    # Group by 'Customer Email' and 'Transaction Hour' and count unique Payment Descriptions
    df['Payment_Descriptions_per_user_per_hour'] = (
            df.groupby(['Customer Email', 'Transaction Hour'])['Payment Description']
                .transform('nunique')
    )
    return df
def extract_bin(desc: str) -> str | None:
    logger.debug(f"Extracting BIN from description: {desc}")
    if pd.isna(desc):
        return None
    digits = re.sub(r"\D", "", str(desc))  # keep digits only
    return digits[:6] if len(digits) >= 6 else None

def one_hot_encode_status(df,columns):
    """
    One-hot encodes 'MPI Status' and 'Auth Status' columns in the dataframe.
    Drops the original columns after encoding.
    """
    logging.basicConfig(level=logging.INFO)
    for col in columns:
        if col in df.columns:
            dummies = pd.get_dummies(df[col], prefix=col.replace(" ", "_"))
            df = pd.concat([df, dummies], axis=1)
            logging.info(f"Added {col} one-hot columns: {list(dummies.columns)}")
            df = df.drop(columns=[col])
    return df


def one_hot_encode_status(df,columns):
    """
    One-hot encodes 'MPI Status' and 'Auth Status' columns in the dataframe.
    Drops the original columns after encoding.
    """
    logging.basicConfig(level=logging.INFO)
    for col in columns:
        if col in df.columns:
            dummies = pd.get_dummies(df[col], prefix=col.replace(" ", "_"))
            df = pd.concat([df, dummies], axis=1)
            logging.info(f"Added {col} one-hot columns: {list(dummies.columns)}")
            df = df.drop(columns=[col])
    return df

# # Example usage:
# df = one_hot_encode_status(df, columns=['MPI Status', 'Auth Status'])

# -----------------------------
# Helpers
# -----------------------------
import json
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

OTHER = "__OTHER__"
NA_TOKEN = "__NA__"


def sanitize_prefix(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_").replace("-", "_")


@dataclass
class CatFeatureSpec:
    cat_col: str
    prefix: str
    min_count: int
    topk_k: int
    # learned on TRAIN ONLY:
    rare_values: List[str]              # values with count < min_count
    freq_map: Dict[str, float]          # normalized freq on (rare-binned) series
    topk_values: List[str]              # frozen Top-K values (labels)
    version: int = 1


def _to_str_series(s: pd.Series) -> pd.Series:
    # stable text with NA token
    return s.astype("string").fillna(NA_TOKEN)


def fit_cat_feature_spec(
    series: pd.Series,
    *,
    min_count: int = 20,
    topk_k: int = 8,
) -> CatFeatureSpec:
    s = _to_str_series(series)

    # counts & rare set (train)
    vc = s.value_counts(dropna=False)
    rare_values = vc[vc < min_count].index.tolist()

    # rare-binned labels (train)
    s_rb = s.where(~s.isin(rare_values), OTHER)

    # normalized frequency map on rare-binned series (train)
    freq = s_rb.value_counts(normalize=True, dropna=False)
    freq_map = {str(k): float(v) for k, v in freq.items()}

    # Top-K from raw counts, excluding NA token optionally
    top_vals = vc.drop(labels=[NA_TOKEN], errors="ignore").head(topk_k).index.tolist()

    return CatFeatureSpec(
        cat_col=series.name,
        prefix=sanitize_prefix(series.name) + "_topk",
        min_count=min_count,
        topk_k=topk_k,
        rare_values=[str(v) for v in rare_values],
        freq_map=freq_map,
        topk_values=[str(v) for v in top_vals],
    )


def apply_cat_feature_spec(
    df: pd.DataFrame,
    spec: CatFeatureSpec,
    *,
    equality_pair_col: Optional[str] = None,
) -> pd.DataFrame:
    logger.info(f"Applying categorical feature spec for column: {spec.cat_col}")
    df = df.copy()
    col = spec.cat_col
    s = _to_str_series(df[col])

    # 1) <cat_col>_rb  (your original contract: label series with rare → OTHER)
    #    Also treat any **unseen** value as OTHER to be conservative.
    is_rare_or_unseen = s.isin(spec.rare_values) | (~s.isin(list(spec.freq_map.keys())))
    rb_series = s.where(~is_rare_or_unseen, OTHER)
    df[f"{col}_rb"] = rb_series

    # 2) <cat_col>_freq  (map from TRAIN freq_map; fallback to OTHER freq or 0.0)
    other_freq = spec.freq_map.get(OTHER, 0.0)
    df[f"{col}_freq"] = rb_series.map(spec.freq_map).fillna(other_freq).astype("float32")

    # 3) <prefix>_<value> one-hots for frozen Top-K + OTHER
    logger.info(f"Creating one-hot columns for Top-K values and OTHER for {spec.cat_col}.")
    in_topk = s.isin(spec.topk_values)
    mapped = s.where(in_topk, OTHER)
    # Ensure all columns exist even if all-zeros in this batch
    for v in spec.topk_values + [OTHER]:
        df[f"{spec.prefix}_{v}"] = (mapped == v).astype("Int8")

    # 4) Optional equality flag: <lower>_eq_<lower>
    if equality_pair_col and equality_pair_col in df.columns:
        logger.info(f"Creating equality flag for {col} and {equality_pair_col}.")
        s2 = _to_str_series(df[equality_pair_col])
        eq_name = f"{sanitize_prefix(col).lower()}_eq_{sanitize_prefix(equality_pair_col).lower()}"
        df[eq_name] = (s == s2).astype("Int8")

    return df


# ---------- Persistence helpers ----------
def save_cat_specs(specs: Dict[str, CatFeatureSpec], path: str) -> None:
    payload = {k: asdict(v) for k, v in specs.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def load_cat_specs(path: str | Path) -> Dict[str, CatFeatureSpec]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out: Dict[str, CatFeatureSpec] = {}
    for k, d in raw.items():
        out[k] = CatFeatureSpec(**d)
    return out


# --- Execution Sample -------------------------------------------------------
if __name__ == "__main__":
    import pandas as pd
    import time
    file_path = "C:/Users/pc/Root/programming/fraud-detection/data/WHITE-LIST AUG.xlsx"
    try:
        df = pd.read_excel(file_path)
        print(f"Loaded {file_path} with shape: {df.shape}")
        start = time.time()
        df_fe, ids = run_feature_engineering(df)
        elapsed = time.time() - start
        print("Feature engineering completed in {:.2f} seconds.".format(elapsed))
        print("Shape after feature engineering:", df_fe.shape)
        print("Engineered columns:", df_fe.columns.tolist())
        if ids is not None:
            print("Sample IDs:\n", ids.head())
    except Exception as e:
        print(f"Error during feature engineering: {e}")
