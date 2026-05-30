import os
import sys
import pandas as pd
from pymongo import MongoClient
from dotenv import load_dotenv

from src.logger import logging
from src.exception import CustomException

load_dotenv()
MONGO_DB_URL = os.getenv("MONGODB_URL")
DB_NAME = "phishguard_db"
TRAIN_COLLECTION = "phishing_data"
METRICS_COLLECTION = "model_metrics"
PRED_HISTORY_COLLECTION = "prediction_history"

def get_mongo_client():
    if not MONGO_DB_URL:
        raise Exception("MONGODB_URL environment variable is missing")
    return MongoClient(MONGO_DB_URL)

def get_training_data() -> pd.DataFrame:
    try:
        logging.info(f"Fetching training data from MongoDB collection {TRAIN_COLLECTION}")
        client = get_mongo_client()
        collection = client[DB_NAME][TRAIN_COLLECTION]
        df = pd.DataFrame(list(collection.find()))
        if "_id" in df.columns:
            df = df.drop(columns=["_id"])
        logging.info(f"Fetched {len(df)} rows from MongoDB")
        return df
    except Exception as e:
        raise CustomException(e, sys)

def upload_training_data(df: pd.DataFrame):
    try:
        logging.info("Uploading data to MongoDB")
        client = get_mongo_client()
        collection = client[DB_NAME][TRAIN_COLLECTION]
        records = df.to_dict(orient="records")
        collection.insert_many(records)
        logging.info(f"Inserted {len(records)} records")
        return len(records)
    except Exception as e:
        raise CustomException(e, sys)

def clear_training_data():
    try:
        client = get_mongo_client()
        collection = client[DB_NAME][TRAIN_COLLECTION]
        result = collection.delete_many({})
        return result.deleted_count
    except Exception as e:
        raise CustomException(e, sys)

def save_model_metrics(metrics: dict):
    try:
        client = get_mongo_client()
        collection = client[DB_NAME][METRICS_COLLECTION]
        collection.insert_one(metrics)
    except Exception as e:
        raise CustomException(e, sys)

def save_prediction_run(summary: dict):
    try:
        client = get_mongo_client()
        collection = client[DB_NAME][PRED_HISTORY_COLLECTION]
        collection.insert_one(summary)
    except Exception as e:
        raise CustomException(e, sys)
