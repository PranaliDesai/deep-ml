import numpy as np

def entropy_and_cross_entropy(P: list[float], Q: list[float]) -> tuple[float, float]:
#    entropy = -sum(p * np.log(p) for p in P if p > 0)
#    cross_entropy = -sum(p * np.log(q) for p, q in zip(P, Q) if p > 0)
#    return float(entropy), float(cross_entropy)

    p = np.array(P)
    q = np.array(Q)

    entropy = -np.sum(p * np.log(np.where(p > 0, p, 1)))
    cross_entropy = -np.sum(p*np.log(q))

    return float(entropy),float(cross_entropy)