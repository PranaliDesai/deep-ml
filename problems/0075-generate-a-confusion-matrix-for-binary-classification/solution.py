import numpy as np

def confusion_matrix(data):
    data = np.array(data)

    y_true = data[:, 0]
    y_pred = data[:, 1]

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))

    ans = [[tp, fn],
           [fp, tn]]

    return ans