import os
import sys
from dataclasses import dataclass
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

from src.logger import logging
from src.exception import CustomException
from src.utils.utils import save_object
from src.data_access.phishing_data import save_model_metrics

@dataclass
class ModelTrainerConfig:
    trained_model_path = os.path.join("/tmp/artifacts" if os.environ.get("VERCEL") else "artifacts", "model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, x_train, y_train, x_test, y_test, preprocessor_path):
        try:
            logging.info("Training HistGradientBoostingClassifier model")
            # HistGradientBoostingClassifier is heavily inspired by LightGBM
            model = HistGradientBoostingClassifier(
                max_iter=100,
                learning_rate=0.1,
                random_state=42
            )
            model.fit(x_train, y_train)

            logging.info("Evaluating model")
            y_pred = model.predict(x_test)
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average="weighted")
            prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
            rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
            cm = confusion_matrix(y_test, y_pred).tolist()

            metrics = {
                "accuracy": acc,
                "f1_score": f1,
                "precision": prec,
                "recall": rec,
                "confusion_matrix": cm,
                "model": "HistGradientBoosting"
            }
            logging.info(f"Metrics: {metrics}")

            import datetime
            metrics['timestamp'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            save_model_metrics(metrics)
            
            # MongoDB's insert_one mutates the dict and adds an ObjectId. Remove it for JSON serialization.
            if '_id' in metrics:
                del metrics['_id']

            logging.info("Saving trained model")
            save_object(self.model_trainer_config.trained_model_path, model)

            return metrics
        except Exception as e:
            raise CustomException(e, sys)
