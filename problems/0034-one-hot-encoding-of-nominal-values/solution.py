import numpy as np

def to_categorical(x, n_col=None):
    if n_col == None:
        n_col = max(x) +1
    encoded = np.zeros((len(x),n_col))

    row = 0
    for i in x:
        encoded[row][i] = 1.0
        row = row+1
    return encoded 