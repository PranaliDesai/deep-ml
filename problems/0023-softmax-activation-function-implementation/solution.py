#import math
#
#def softmax(scores: list[float]) -> list[float]:
#    max_z = max(scores)
#    scores = [z - max_z for z in scores]
#    sum_ez = sum([math.e**z for z in scores])
#    return [math.e**z / sum_ez for z in scores]
#
#
import numpy as np

def softmax(scores: list[float]) -> list[float]:
    z = np.array(scores)
    max_z = np.max(z)
    stable = z - max_z

    exp_z = np.exp(stable)
    sum_ez = np.sum(exp_z)

    return (exp_z / sum_ez).tolist()