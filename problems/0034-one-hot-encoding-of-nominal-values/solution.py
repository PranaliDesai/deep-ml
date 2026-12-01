import numpy as np

def to_categorical(x, n_col=None):
    if n_col is None:
        n_col = max(x) + 1

    encoded = np.zeros((len(x), n_col))

    for row, col in enumerate(x):
        encoded[row, col] = 1.0

    return encoded