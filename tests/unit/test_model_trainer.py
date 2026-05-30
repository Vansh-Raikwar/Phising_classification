import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

def make_synthetic_data(n_train=200, n_test=50):
    rng = np.random.default_rng(42)
    X_train = rng.standard_normal((n_train, 30))
    y_train = rng.integers(0, 2, n_train)
    X_test  = rng.standard_normal((n_test, 30))
    y_test  = rng.integers(0, 2, n_test)
    return X_train, y_train, X_test, y_test

def test_model_trainer_saves_pkl(tmp_path):
    model_path = str(tmp_path / "model.pkl")
    import unittest.mock as mock
    with mock.patch('src.components.model_trainer.save_model_metrics'):
        from src.components.model_trainer import ModelTrainer
        trainer = ModelTrainer()
        trainer.model_trainer_config.trained_model_path = model_path
        X_train, y_train, X_test, y_test = make_synthetic_data()
        trainer.initiate_model_trainer(X_train, y_train, X_test, y_test, "fake_path")
    assert os.path.exists(model_path)
