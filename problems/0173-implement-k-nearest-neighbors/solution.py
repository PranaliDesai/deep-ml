import numpy as np

def k_nearest_neighbors(points, query_point, k):
    X = np.array(points, dtype=float)
    query = np.array(query_point, dtype=float)

    distances = np.sqrt(np.sum((X - query) ** 2, axis=1))

    indices = np.argsort(distances, kind="stable")[:k]

    return [points[i] for i in indices]