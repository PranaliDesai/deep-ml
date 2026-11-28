
import numpy as np

def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for logistic regression,
    optimizing parameters with Binary Cross Entropy loss.
    """

    N, D = X.shape

    # Initialize parameters
    weights = np.zeros(D)
    bias = 0.0

    losses = []

    for _ in range(iterations):

        # 1. Calculate predictions
        z = X @ weights + bias
        y_pred = 1 / (1 + np.exp(-z))

        # 2. Calculate Binary Cross-Entropy loss
        loss = -np.sum(
            y * np.log(y_pred) +
            (1 - y) * np.log(1 - y_pred)
        )
        losses.append(float(loss))

        # 3. Calculate gradients
        error = y_pred - y

        dw = X.T @ error
        db = np.sum(error)

        # 4. Update parameters
        weights -= learning_rate * dw
        bias -= learning_rate * db

    coefficients = [round(bias, 4)] + [round(w, 4) for w in weights]

    losses = [round(loss, 4) for loss in losses]

    return coefficients, losses
