import numpy as np

def calculate_matrix_mean(matrix: list[list[float]], mode: str) -> list[float]:
    a = np.array(matrix)

    if a.ndim != 2 or a.size == 0:
        raise ValueError("Input must be a non-empty 2D matrix")

    if mode == 'column':
        a = a.T
    elif mode != 'row':
        raise ValueError("Invalid mode")

    n, m = a.shape

    means = np.zeros(n)
    variances = np.zeros(n)

    for i in range(n):

        # First pass: Calculate mean
        total = 0
        for j in range(m):
            total += a[i][j]

        mean = total / m
        means[i] = mean

        # # Second pass: Calculate variance
        # variance_sum = 0
        # for j in range(m):
        #     variance_sum += (a[i][j] - mean) ** 2

        # variances[i] = variance_sum / m

    return means.tolist() #, variances.tolist()