import numpy as np

def matrix_dot_vector(a: list[list[int | float]], b: list[int | float]) -> list[int | float]:
    A = np.array(a)
    B = np.array(b)

    if A.ndim != 2 or B.ndim != 1:
        return -1

    if A.shape[1] != B.shape[0]:
        return -1

    m, n = A.shape
    C = np.zeros(m)

    for i in range(m):
        for j in range(n):
            C[i] += A[i][j] * B[j]

    return C.tolist()