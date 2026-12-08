import numpy as np

def pca(data: np.ndarray, k: int) -> np.ndarray:

    # 1. Standardize the data
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    std = np.where(std == 0, 1, std)

    X = (data - mean) / std

    # 2. Calculate covariance matrix
    covariance = (X.T @ X) / (X.shape[0] - 1)

    # 3. Calculate eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    # 4. Sort eigenvalues in descending order
    indices = np.argsort(eigenvalues)[::-1]

    # 5. Select top k eigenvectors
    components = eigenvectors[:, indices[:k]]

    # 6. Fix eigenvector signs
    for i in range(k):
        for value in components[:, i]:
            if abs(value) > 1e-10:
                if value < 0:
                    components[:, i] *= -1
                break

    return np.round(components, 4)