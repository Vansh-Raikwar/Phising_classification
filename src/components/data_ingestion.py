import os
import sys
from dataclasses import dataclass
from src.logger import logging
from src.exception import CustomException
from src.data_access.phishing_data import get_training_data

@dataclass
class DataIngestionConfig:
    raw_data_dir: str = os.path.join("/tmp/artifacts" if os.environ.get("VERCEL") else "artifacts", "raw_data")

class DataIngestion:
    def __init__(self):
        self.config = DataIngestionConfig()

    def initiate_data_ingestion(self) -> str:
        logging.info("Starting data ingestion from MongoDB")
        try:
            df = get_training_data()
            if df.empty:
                raise Exception("No data found in MongoDB. Please upload data first.")
            os.makedirs(self.config.raw_data_dir, exist_ok=True)
            raw_path = os.path.join(self.config.raw_data_dir, "phishing_data.csv")
            df.to_csv(raw_path, index=False, header=True)
            logging.info(f"Data saved to {raw_path}")
            return raw_path
        except Exception as e:
            raise CustomException(e, sys)
