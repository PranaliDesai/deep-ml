import numpy as np

def calculate_covariance_matrix(vectors):
    vectors = np.array(vectors)

    n_observations = vectors.shape[1]

    means = np.mean(vectors, axis=1, keepdims=True)

    centered = vectors - means

    covariance = centered @ centered.T / (n_observations - 1)

    return covariance.tolist()