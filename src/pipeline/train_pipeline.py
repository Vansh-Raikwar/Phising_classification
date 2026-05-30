import sys
import json
from src.logger import logging
from src.exception import CustomException
from src.components.data_ingestion import DataIngestion
from src.components.data_validation import DataValidation
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

class TrainingPipeline:
    def __init__(self):
        self.data_ingestion = DataIngestion()
        
    def run_pipeline(self):
        """Standard run pipeline used by CLI or tests"""
        try:
            logging.info("Starting Training Pipeline")
            raw_data_dir = self.data_ingestion.initiate_data_ingestion()
            
            data_validation = DataValidation(raw_data_dir)
            valid_data_dir = data_validation.initiate_data_validation()
            
            data_transformation = DataTransformation(valid_data_dir)
            x_train, y_train, x_test, y_test, preprocessor_path = data_transformation.initiate_data_transformation()
            
            model_trainer = ModelTrainer()
            metrics = model_trainer.initiate_model_trainer(x_train, y_train, x_test, y_test, preprocessor_path)
            logging.info("Training Pipeline Completed Successfully")
            return metrics
        except Exception as e:
            raise CustomException(e, sys)

    def run_pipeline_with_progress(self):
        """Generator that yields progress for SSE."""
        try:
            yield f"data: {json.dumps({'stage': 'ingestion', 'status': 'running', 'msg': 'Connecting to MongoDB and fetching training data...'})}\n\n"
            raw_data_dir = self.data_ingestion.initiate_data_ingestion()
            yield f"data: {json.dumps({'stage': 'ingestion', 'status': 'done', 'msg': 'Data ingested successfully.'})}\n\n"

            yield f"data: {json.dumps({'stage': 'validation', 'status': 'running', 'msg': 'Validating schema columns and data types...'})}\n\n"
            data_validation = DataValidation(raw_data_dir)
            valid_data_dir = data_validation.initiate_data_validation()
            yield f"data: {json.dumps({'stage': 'validation', 'status': 'done', 'msg': 'Validation passed. No missing features.'})}\n\n"

            yield f"data: {json.dumps({'stage': 'transformation', 'status': 'running', 'msg': 'Applying SMOTE and StandardScaler...'})}\n\n"
            data_transformation = DataTransformation(valid_data_dir)
            x_train, y_train, x_test, y_test, preprocessor_path = data_transformation.initiate_data_transformation()
            yield f"data: {json.dumps({'stage': 'transformation', 'status': 'done', 'msg': 'Class imbalance resolved. Scaler saved.'})}\n\n"

            yield f"data: {json.dumps({'stage': 'training', 'status': 'running', 'msg': 'Training HistGradientBoosting classifier...'})}\n\n"
            model_trainer = ModelTrainer()
            metrics = model_trainer.initiate_model_trainer(x_train, y_train, x_test, y_test, preprocessor_path)
            yield f"data: {json.dumps({'stage': 'training', 'status': 'done', 'msg': 'Model converged and evaluated.', 'metrics': metrics})}\n\n"
            
            yield f"data: {json.dumps({'stage': 'complete', 'status': 'complete', 'msg': 'Training completed successfully'})}\n\n"
        except Exception as e:
            msg = str(e)
            yield f"data: {json.dumps({'stage': 'error', 'status': 'error', 'msg': f'Pipeline failed: {msg}'})}\n\n"
