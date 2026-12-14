import math

def tanh(x: float) -> float:
    """
    Implements the Tanh (hyperbolic tangent) activation function.

    Args:
        x (float): Input value

    Returns:
        float: The tanh of the input, rounded to 4 decimal places
    """
    # Your code here
    e_pos = math.e**x
    e_neg = math.e**-x
    numerator = e_pos - e_neg
    denominator = e_pos + e_neg
    return (numerator/denominator)