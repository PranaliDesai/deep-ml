def min_max(x: list[float]) -> list[float]:

    min_val = min(x)
    max_val = max(x)

    if max_val == min_val:
        return [0.0] * len(x)

    result = []

    for value in x:
        normalized = (value - min_val) / (max_val - min_val)
        result.append(float(normalized))

    return result