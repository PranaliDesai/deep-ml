import numpy as np

def kv_cache_attention_step(x_new, W_Q, W_K, W_V, cache):

    # Project only the new token
    q = x_new @ W_Q
    k = x_new @ W_K
    v = x_new @ W_V

    # Initialize or extend the KV cache
    if cache is None:
        K_new = k[None, :]
        V_new = v[None, :]
    else:
        K_cache, V_cache = cache

        K_new = np.concatenate(
            [K_cache, k[None, :]], axis=0
        )
        V_new = np.concatenate(
            [V_cache, v[None, :]], axis=0
        )

    # Scaled dot-product attention
    scores = q @ K_new.T / np.sqrt(q.shape[-1])

    # Numerically stable softmax
    exp_scores = np.exp(scores - np.max(scores))
    attention = exp_scores / np.sum(exp_scores)

    # Weighted sum of cached values
    output = attention @ V_new

    return output, (K_new, V_new)