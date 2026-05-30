import os
import sys
import pandas as pd
from dataclasses import dataclass

from src.logger import logging
from src.exception import CustomException
from src.utils.utils import get_feature_columns, TARGET_COLUMN

@dataclass
class DataValidationConfig:
    valid_data_dir: str = os.path.join("/tmp/artifacts" if os.environ.get("VERCEL") else "artifacts", "valid_data")

class DataValidation:
    def __init__(self, raw_data_file_path: str):
        self.raw_data_file_path = raw_data_file_path
        self.config = DataValidationConfig()

    def initiate_data_validation(self) -> str:
        logging.info("Starting Data Validation")
        try:
            df = pd.read_csv(self.raw_data_file_path)

            expected_columns = get_feature_columns() + [TARGET_COLUMN]
            missing_cols = [col for col in expected_columns if col not in df.columns]
            if missing_cols:
                raise Exception(f"Missing columns: {missing_cols}")

            os.makedirs(self.config.valid_data_dir, exist_ok=True)
            valid_path = os.path.join(self.config.valid_data_dir, "phishing_data.csv")
            df.to_csv(valid_path, index=False)
            logging.info("Data Validation successful.")
            return self.config.valid_data_dir
        except Exception as e:
            raise CustomException(e, sys)
