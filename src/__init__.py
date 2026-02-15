"""
Time-to-payment model package.
- preprocess: prepare_x() for inference.
- train_mlflow: train top-8 LGBM and log to MLflow.
- predict: load model from MLflow and predict.
"""

from src.preprocess import prepare_x

__all__ = ["prepare_x"]
