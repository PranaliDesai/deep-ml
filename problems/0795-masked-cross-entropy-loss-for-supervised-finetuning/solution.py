import numpy as np

def masked_ce_loss(logits, targets, mask):

    if not np.any(mask):
        return 0.0

    # 1. Numerically stable log-softmax
    z = logits - np.max(logits, axis=1, keepdims=True)

    log_probs = z - np.log(
        np.sum(np.exp(z), axis=1, keepdims=True)
    )

    # 2. Cross-entropy for each token
    N = logits.shape[0]
    losses = -log_probs[np.arange(N), targets]

    # 3. Average only over unmasked tokens
    return float(np.mean(losses[mask]))