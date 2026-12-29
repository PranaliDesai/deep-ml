import numpy as np

def cross_attention(decoder_x, encoder_out, W_q, W_k, W_v,
                    src_pad_mask=None):

    Q = decoder_x @ W_q
    K = encoder_out @ W_k
    V = encoder_out @ W_v

    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)

    if src_pad_mask is not None:
        scores = np.where(src_pad_mask == 1, -np.inf, scores)

    row_max = np.max(scores, axis=-1, keepdims=True)
    row_max = np.where(np.isfinite(row_max), row_max, 0)

    exp_scores = np.exp(scores - row_max)

    den = np.sum(exp_scores, axis=-1, keepdims=True)
    weights = exp_scores / np.where(den > 0, den, 1)

    return weights @ V, weights