"""Shared metrics and read-only verification of saved predictions."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from .config import table

def scores(y,p):
    return dict(MAE=mean_absolute_error(y,p), RMSE=np.sqrt(mean_squared_error(y,p)), R2=r2_score(y,p))


def verify_saved():
    metrics = table("test_metrics").set_index("Model")
    predictions = table("test_predictions")
    for name, row in metrics.iterrows():
        np.testing.assert_allclose(
            list(scores(predictions.target, predictions[name]).values()),
            row[["MAE", "RMSE", "R2"]].astype(float))
    return metrics[["MAE", "RMSE", "R2"]]
