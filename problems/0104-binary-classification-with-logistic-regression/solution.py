import numpy as np

def predict_logistic(X: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    """
    Implements binary classification prediction using Logistic Regression.
    """

    # Step 1: Linear output
    z = X @ weights + bias

    # Step 2: Apply sigmoid
    probabilities = 1 / (1 + np.exp(-z))

    # Step 3: Apply threshold and convert to integers
    predictions = (probabilities >= 0.5).astype(int)

    return predictions