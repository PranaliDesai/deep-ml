import numpy as np

def calculate_covariance_matrix(vectors):
    vectors = np.array(vectors, dtype=float)

    n_features = vectors.shape[0]
    n_observations = vectors.shape[1]

    means = np.mean(vectors, axis=1)

    covariance = np.zeros((n_features, n_features))

    for i in range(n_features):
        for j in range(n_features):
            cov = np.sum(
                (vectors[i] - means[i]) *
                (vectors[j] - means[j])
            ) / (n_observations - 1)

            covariance[i, j] = cov

    return covariance.tolist()