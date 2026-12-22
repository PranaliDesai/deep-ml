import numpy as np

def smooth_labels(y_true, num_classes, epsilon):
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be between 0 and 1")

    N = len(y_true)
    K = num_classes

    targets = np.full((N, K), epsilon / K)
    targets[np.arange(N), y_true] += 1 - epsilon

    return targets


def label_smoothing_cross_entropy(
    logits, y_true, num_classes, epsilon=0.1, round_decimals=None
):
    if logits.ndim != 2 or logits.shape[1] != num_classes:
        raise ValueError("Invalid logits shape")

    # 1. Generate smoothed targets
    targets = smooth_labels(y_true, num_classes, epsilon)

    # 2. Numerically stable log-softmax
    z = logits - np.max(logits, axis=1, keepdims=True)

    log_probs = z - np.log(
        np.sum(np.exp(z), axis=1, keepdims=True)
    )

    # 3. Cross-entropy per sample
    losses = -np.sum(targets * log_probs, axis=1)

    # 4. Mean loss
    loss = float(np.mean(losses))

    if round_decimals is not None:
        loss = round(loss, round_decimals)

    return loss