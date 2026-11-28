
import numpy as np

def rmse(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("Arrays must have the same shape and cannot be empty")

    diff = y_true - y_pred
    result = np.sqrt(np.mean(diff ** 2))

    return round(float(result), 3)