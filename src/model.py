
"""
model.py: XGBoost fraud prediction serving script

Project structure:
- src/data_loader.py: Data loading and validation
- src/feature_engineering.py: Feature engineering pipeline
- src/model.py: Model loading and prediction
- config.yaml: System configuration
- model/: Contains trained model files (xgb_model.json, xgb_model_params.pkl)
"""

import numpy as np
import pandas as pd
import xgboost as xgb
import logging
import yaml
from pathlib import Path

# Load config
CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"
with open(CONFIG_PATH, "r") as f:
	config = yaml.safe_load(f)

MODEL_DIR = Path(__file__).parent.parent / "model"
MODEL_JSON = MODEL_DIR / "xgb_model.json"
MODEL_PARAMS = MODEL_DIR / "xgb_model_params.pkl"


class FraudModel:
	def __init__(self, model_json_path, feature_names):
		self.bst = xgb.Booster()
		self.bst.load_model(str(model_json_path))
		self.feature_names = feature_names

	def predict(self, df):
		dmatrix = xgb.DMatrix(df[self.feature_names].values, feature_names=self.feature_names)
		preds = self.bst.predict(dmatrix)
		return preds

def load_data(file_path):
	df = pd.read_excel(file_path)
	return df

def batch_run(df, model):
	# Detach Reference column
	if "Reference" not in df.columns:
		raise ValueError("Input DataFrame must contain 'Reference' column.")
	refs = df["Reference"].copy()
	df_pred = df.drop(columns=["Reference"])
	preds = model.predict(df_pred)
	# Attach Reference back to output
	out = pd.DataFrame({"Reference": refs, "fraud_proba": preds})
	return out


if __name__ == "__main__":
	logging.basicConfig(level=logging.INFO)
	# Load feature-engineered data
	file_path = config["FILE_PATH"]
	logging.info(f"Loading data from {file_path}")
	df = load_data(file_path)

	# NOTE: You should run feature engineering before prediction
	# from src.feature_engineering import run_feature_engineering
	# df_fe, ids = run_feature_engineering(df)
	# For demo, assume df is already engineered

	# Load feature names (should match training)
	ignore_cols = ["Reference", "is_fraud"]
	feature_names = [c for c in df.columns if c not in ignore_cols]

	# Load trained XGBoost model
	logging.info(f"Loading XGBoost model from {MODEL_JSON}")
	model = FraudModel(MODEL_JSON, feature_names)

	# Batch prediction
	logging.info(f"Running batch prediction on {len(df)} rows.")
	out = batch_run(df, model)
	print(out.head())

	# --- Training, evaluation, and feature importance code omitted ---
	# See notebook or training script for:
	# - Data splitting and numeric feature selection
	# - Model training and cross-validation
	# - Feature importance analysis
	# - Metrics: ROC AUC, PR AUC, F1, accuracy, confusion matrix, etc.
	# - Plotting feature importance
