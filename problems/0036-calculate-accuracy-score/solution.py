import numpy as np

def accuracy_score(y_true, y_pred):
    indices = np.where(y_true == y_pred)[0]
    return len(indices)/len(y_pred)