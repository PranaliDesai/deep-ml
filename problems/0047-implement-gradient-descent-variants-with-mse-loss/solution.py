import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.

    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size
        n_epochs: Number of complete passes through the dataset
        batch_size: Mini-batch size
        method: 'batch', 'stochastic', or 'mini_batch'

    Returns:
        Optimized weights
    """

    m, n = X.shape
    y = y.reshape(-1, 1)
    weights = weights.reshape(n, 1)

    for epoch in range(n_epochs):

        if method == 'batch':
            X_batch = X
            y_batch = y
            k = m

            y_pred = X_batch @ weights
            error = y_pred - y_batch
            gradient = (2 / k) * X_batch.T @ error

            weights = weights - learning_rate * gradient

        elif method == 'stochastic':
            for i in range(m):
                X_batch = X[i:i+1, :]
                y_batch = y[i:i+1, :]
                k = 1

                y_pred = X_batch @ weights
                error = y_pred - y_batch
                gradient = (2 / k) * X_batch.T @ error

                weights = weights - learning_rate * gradient

        elif method == 'mini_batch':
            for start in range(0, m, batch_size):
                end = min(start + batch_size, m)

                X_batch = X[start:end, :]
                y_batch = y[start:end, :]
                k = end - start

                y_pred = X_batch @ weights
                error = y_pred - y_batch
                gradient = (2 / k) * X_batch.T @ error

                weights = weights - learning_rate * gradient

        else:
            raise ValueError("Invalid method")

    return weights.flatten()