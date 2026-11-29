import numpy as np

def feature_scaling(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

    # Standardization
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0, ddof=0)

    # Avoid division by zero for constant columns
    std[std == 0] = 1.0

    standardized_data = (data - mean) / std

    # Min-Max normalization
    min_val = np.min(data, axis=0)
    max_val = np.max(data, axis=0)

    denominator = max_val - min_val
    denominator[denominator == 0] = 1.0

    normalized_data = (data - min_val) / denominator

    # Round to 4 decimal places
    standardized_data = np.round(standardized_data, 4)
    normalized_data = np.round(normalized_data, 4)

    return standardized_data, normalized_data