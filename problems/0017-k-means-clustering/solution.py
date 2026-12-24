import numpy as np

def k_means_clustering(points, k, initial_centroids, max_iterations):
    X = np.array(points, dtype=float)
    centroids = np.array(initial_centroids, dtype=float)

    for _ in range(max_iterations):

        # 1. Calculate pairwise distances
        distances = np.sqrt(
            np.sum(
                (X[:, None, :] - centroids[None, :, :]) ** 2,
                axis=2
            )
        )

        # 2. Assign each point to its closest centroid
        labels = np.argmin(distances, axis=1)

        # 3. Update centroids
        new_centroids = centroids.copy()

        for i in range(k):
            cluster_points = X[labels == i]

            if len(cluster_points) > 0:
                new_centroids[i] = np.mean(cluster_points, axis=0)

        # 4. Check convergence
        if np.allclose(centroids, new_centroids):
            centroids = new_centroids
            break

        centroids = new_centroids

    return [tuple(c) for c in centroids]