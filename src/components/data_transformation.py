import os
import sys
import pandas as pd
from dataclasses import dataclass
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler

from src.logger import logging
from src.exception import CustomException
from src.utils.utils import get_feature_columns, TARGET_COLUMN, save_object

@dataclass
class DataTransformationConfig:
    preprocessor_path: str = os.path.join("/tmp/artifacts" if os.environ.get("VERCEL") else "artifacts", "preprocessor.pkl")
    transformed_dir: str = os.path.join("/tmp/artifacts" if os.environ.get("VERCEL") else "artifacts", "transformed")

class DataTransformation:
    def __init__(self, valid_data_dir: str):
        self.valid_data_dir = valid_data_dir
        self.config = DataTransformationConfig()

    def initiate_data_transformation(self):
        logging.info("Starting Data Transformation")
        try:
            valid_file = os.path.join(self.valid_data_dir, "phishing_data.csv")
            df = pd.read_csv(valid_file)

            if TARGET_COLUMN not in df.columns:
                raise Exception("Target column not found in data.")

            features = get_feature_columns()
            X = df[features]
            y = df[TARGET_COLUMN]
            y = y.map({-1: 0, 1: 1})  # map to 0/1 for lgbm

            logging.info(f"Applying SMOTE to balance classes. Original shape: {X.shape}")
            smote = SMOTE(random_state=42)
            X_res, y_res = smote.fit_resample(X, y)

            logging.info("Scaling features with StandardScaler")
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_res)

            save_object(self.config.preprocessor_path, scaler)
            logging.info("Preprocessor saved.")

            # Simple 80/20 train/test split
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_res, test_size=0.2, random_state=42)

            return X_train, y_train, X_test, y_test, self.config.preprocessor_path
        except Exception as e:
            raise CustomException(e, sys)
