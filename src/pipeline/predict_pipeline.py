import os
import sys
import pandas as pd
from dataclasses import dataclass
from src.logger import logging
from src.exception import CustomException
from src.utils.utils import load_object, get_feature_columns
from src.data_access.phishing_data import save_prediction_run
import datetime

MODEL_PATH = os.path.join("artifacts", "model.pkl")
PREPROCESSOR_PATH = os.path.join("artifacts", "preprocessor.pkl")
PREDICTIONS_DIR = "/tmp/prediction_artifacts" if os.environ.get("VERCEL") else "prediction_artifacts"

@dataclass
class PredictionFileDetail:
    prediction_file_path: str
    total_records: int
    phishing_count: int
    legitimate_count: int

class PredictionPipeline:
    def __init__(self):
        pass

    def run_pipeline(self, file_bytes) -> PredictionFileDetail:
        logging.info("Starting prediction pipeline for batch CSV")
        try:
            df = pd.read_csv(file_bytes)
            
            # Validate columns
            expected_columns = get_feature_columns()
            missing = [c for c in expected_columns if c not in df.columns]
            if missing:
                raise Exception(f"Missing required columns in CSV: {missing}")
                
            features = df[expected_columns]
            
            # Load artifacts
            logging.info("Loading preprocessor and model")
            if not os.path.exists(MODEL_PATH) or not os.path.exists(PREPROCESSOR_PATH):
                raise Exception("Model or preprocessor not found. Please run Training Pipeline first.")
                
            scaler = load_object(PREPROCESSOR_PATH)
            model = load_object(MODEL_PATH)
            
            logging.info("Scaling features and running predictions")
            scaled_features = scaler.transform(features)
            preds = model.predict(scaled_features)
            
            # Map predictions
            df['Prediction_Raw'] = preds
            df['Prediction_Label'] = df['Prediction_Raw'].map({0: 'Phishing (-1)', 1: 'Legitimate (1)'})
            
            phishing_count = int(sum(preds == 0))
            legit_count = int(sum(preds == 1))
            total = len(preds)
            
            # Save file
            os.makedirs(PREDICTIONS_DIR, exist_ok=True)
            out_filename = f"predictions_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            out_path = os.path.join(PREDICTIONS_DIR, out_filename)
            df.to_csv(out_path, index=False)
            logging.info(f"Predictions saved to {out_path}")
            
            # Save run metrics
            save_prediction_run({
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "total_records": total,
                "phishing_count": phishing_count,
                "legitimate_count": legit_count,
                "output_file": out_filename
            })
            
            return PredictionFileDetail(out_path, total, phishing_count, legit_count)
            
        except Exception as e:
            raise CustomException(e, sys)

    def predict_single(self, feature_dict: dict) -> dict:
        logging.info("Starting single prediction")
        try:
            expected_columns = get_feature_columns()
            missing = [c for c in expected_columns if c not in feature_dict]
            if missing:
                raise Exception(f"Missing required columns: {missing}")

            df = pd.DataFrame([feature_dict])
            features = df[expected_columns]

            if not os.path.exists(MODEL_PATH) or not os.path.exists(PREPROCESSOR_PATH):
                raise Exception("Model or preprocessor not found. Please train the model first.")

            scaler = load_object(PREPROCESSOR_PATH)
            model = load_object(MODEL_PATH)

            scaled_features = scaler.transform(features)
            pred = model.predict(scaled_features)[0]
            
            result_label = "Phishing" if pred == 0 else "Legitimate"

            save_prediction_run({
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "total_records": 1,
                "phishing_count": 1 if pred == 0 else 0,
                "legitimate_count": 1 if pred == 1 else 0,
                "type": "single"
            })

            return {"prediction": int(pred), "label": result_label}
        except Exception as e:
            raise CustomException(e, sys)
