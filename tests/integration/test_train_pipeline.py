import os
import sys
import pandas as pd
import pytest
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from src.utils.utils import get_feature_columns, TARGET_COLUMN
import numpy as np

def make_training_df(n=200):
    rng = np.random.default_rng(42)
    cols = get_feature_columns()
    X = rng.integers(-1, 2, size=(n, len(cols)))
    y = np.where(rng.random(n) > 0.5, 1, -1)
    df = pd.DataFrame(X, columns=cols)
    df[TARGET_COLUMN] = y
    return df

def test_train_pipeline_end_to_end(tmp_path):
    df = make_training_df(200)
    with mock.patch('src.components.data_ingestion.get_training_data', return_value=df), \
         mock.patch('src.components.model_trainer.save_model_metrics'):

        import src.components.data_ingestion as di
        import src.components.data_transformation as dt
        import src.components.model_trainer as mt

        di.DataIngestionConfig.raw_data_dir = str(tmp_path / "raw")
        dt.DataTransformationConfig.preprocessor_path = str(tmp_path / "preprocessor.pkl")
        dt.DataTransformationConfig.transformed_dir = str(tmp_path / "transformed")
        mt.ModelTrainerConfig.trained_model_path = str(tmp_path / "model.pkl")

        from src.pipeline.train_pipeline import TrainingPipeline
        pipeline = TrainingPipeline()
        metrics = pipeline.run_pipeline()

    assert 'accuracy' in metrics
    assert os.path.exists(str(tmp_path / "model.pkl"))
