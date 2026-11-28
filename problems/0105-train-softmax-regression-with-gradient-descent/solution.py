
import numpy as np

def train_softmaxreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[list[float]], list[float]]:

    N, D = X.shape
    C = int(np.max(y)) + 1

    # Add bias column as the first column
    X = np.column_stack((np.ones(N), X))

    # Initialize coefficients: C classes x (D + 1) features
    W = np.zeros((C, D + 1))

    # One-hot encode labels
    Y = np.eye(C)[y]

    losses = []

    for _ in range(iterations):

        # 1. Calculate logits
        z = X @ W.T

        # 2. Apply softmax (numerically stable)
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        y_pred = exp_z / np.sum(exp_z, axis=1, keepdims=True)

        # 3. Calculate sum-based cross-entropy loss
        loss = -np.sum(Y * np.log(np.clip(y_pred, 1e-15, 1.0)))
        losses.append(float(loss))

        # 4. Calculate gradients
        error = y_pred - Y
        dW = error.T @ X

        # 5. Update coefficients
        W -= learning_rate * dW

    # Round coefficients and losses
    coefficients = np.round(W, 4).tolist()
    losses = np.round(losses, 4).tolist()

    return coefficients, losses
