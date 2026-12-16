import numpy as np
import math

def log_softmax(scores: list) -> np.ndarray:
#    max_z = max(scores)
#    scores = [z - max_z for z in scores]
#    sum_ez = sum([math.e**z for z in scores])
#    log_sum = np.log(sum_ez)
#    return [z - log_sum for z in scores]
#

    z = np.array(scores)
    max_z = np.max(z)
    z = z - max_z

    sum_ez = np.sum((ma.e)**z)
    log_sum = np.log(sum_ez)

    return z - log_sum