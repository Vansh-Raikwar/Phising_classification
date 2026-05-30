import os
import sys
import dill
import yaml
import pandas as pd
from src.exception import CustomException

SCHEMA_FILE_PATH = os.path.join("config", "schema.yaml")
TARGET_COLUMN = "Result"

def save_object(file_path, obj):
    """Save an object to a file path using dill."""
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)
    except Exception as e:
        raise CustomException(e, sys)

def load_object(file_path):
    """Load an object from a file path using dill."""
    try:
        with open(file_path, "rb") as file_obj:
            return dill.load(file_obj)
    except Exception as e:
        raise CustomException(e, sys)

def get_feature_columns() -> list:
    """Read feature columns from schema.yaml"""
    try:
        with open(SCHEMA_FILE_PATH, "r") as file:
            schema = yaml.safe_load(file)
        columns = list(schema['columns'].keys())
        if TARGET_COLUMN in columns:
            columns.remove(TARGET_COLUMN)
        return columns
    except Exception as e:
        raise CustomException(e, sys)

def write_yaml_file(file_path: str, content: object, replace: bool = False) -> None:
    """Writes a dictionary object into a yaml file."""
    try:
        if replace:
            if os.path.exists(file_path):
                os.remove(file_path)
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w") as file:
            yaml.dump(content, file)
    except Exception as e:
        raise CustomException(e, sys)
