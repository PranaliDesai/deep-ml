import numpy as np

def soft_threshold(w: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(w) * np.maximum(np.abs(w) - threshold, 0)


def l1_regularization_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.1,
    learning_rate: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-4
) -> tuple:

    n_samples, n_features = X.shape
    weights = np.zeros(n_features)
    bias = 0.0

    for _ in range(max_iter):

        # 1. Forward pass
        y_pred = X @ weights + bias
        error = y_pred - y

        # 2. Compute gradients
        dw = (X.T @ error) / n_samples
        db = np.mean(error)

        # 3. Standard gradient descent
        w_temp = weights - learning_rate * dw
        bias_new = bias - learning_rate * db

        # 4. Soft-thresholding (L1 regularization)
        w_new = soft_threshold(
            w_temp, learning_rate * alpha
        )

        # 5. Check convergence
        converged = np.linalg.norm(w_new - weights) < tol

        weights = w_new
        bias = bias_new

        if converged:
            break

    return weights, bias