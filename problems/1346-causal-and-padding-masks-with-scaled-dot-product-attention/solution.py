import torch
import torch.nn as nn
import torch.nn.functional as F

def attention(q, k, v, key_padding_mask=None, causal=False):
    attn_mask = None

    # 1. Padding mask
    if key_padding_mask is not None:
        attn_mask = key_padding_mask[:, None, None, :]

    # 2. Causal mask
    if causal:
        T_q = q.shape[-2]
        T_k = k.shape[-2]

        causal_mask = torch.ones(
            T_q, T_k, dtype=torch.bool, device=q.device
        ).tril()

        # 3. Combine masks
        if attn_mask is None:
            attn_mask = causal_mask
        else:
            attn_mask = attn_mask & causal_mask

    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask
    )
