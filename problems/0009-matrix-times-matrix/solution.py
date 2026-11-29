import numpy as np

def matrixmul(a: list[list[int | float]],
              b: list[list[int | float]]) -> list[list[int | float]]:

    A = np.array(a)
    B = np.array(b)

    if A.ndim != 2 or B.ndim != 2:
        return -1

    if A.shape[1] != B.shape[0]:
        return -1

    m, n = A.shape
    _, p = B.shape

    C = np.zeros((m, p))

    for i in range(m):
        for j in range(p):
            for k in range(n):
                C[i][j] += A[i][k] * B[k][j]

    return C.tolist()