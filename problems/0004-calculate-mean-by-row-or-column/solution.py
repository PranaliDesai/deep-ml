import numpy as np

def calculate_matrix_mean(matrix: list[list[float]], mode: str) -> list[float]:
    a = np.array(matrix)

    if mode == 'column':
        n = a.shape[1]
        m = a.shape[0]
    else:
        n = a.shape[0]
        m = a.shape[1]

    means = np.zeros(n)

    for i in range(n):
        total = 0
        for j in range(m):
            if mode == 'column':
                total += a[j][i]
            else:
                total += a[i][j]

        means[i] = total / m

    return means.tolist()