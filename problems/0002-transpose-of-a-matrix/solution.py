import numpy as np

def transpose_matrix(a: list[list[int | float]]) -> list[list[int | float]]:
    A = np.array(a)

    if A.ndim != 2:
        return -1

    m, n = A.shape
    C = np.zeros((n, m))

    for i in range(m):
        for j in range(n):
            C[j][i] = A[i][j]

    return C.tolist()