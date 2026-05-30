import os
import sys
import tempfile
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from src.utils.utils import get_feature_columns, TARGET_COLUMN

def make_sample_df(n=100):
    rng = np.random.default_rng(42)
    cols = get_feature_columns()
    X = rng.integers(-1, 2, size=(n, len(cols)))
    y = np.where(rng.random(n) > 0.5, 1, -1)
    df = pd.DataFrame(X, columns=cols)
    df[TARGET_COLUMN] = y
    return df

def test_feature_columns_count():
    assert len(get_feature_columns()) == 30

def test_smote_balances_classes():
    from imblearn.over_sampling import SMOTE
    df = make_sample_df(50)
    cols = get_feature_columns()
    X = df[cols].values
    y = np.where(df[TARGET_COLUMN].values == -1, 0, 1)

    X_imb = np.vstack([X[:40], X[:10]])
    y_imb = np.hstack([np.zeros(40), np.ones(10)])

    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_imb, y_imb)
    assert sum(y_res == 0) == sum(y_res == 1)
