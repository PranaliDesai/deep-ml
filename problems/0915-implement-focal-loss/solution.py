import torch
import torch.nn.functional as F

def focal_loss(logits, targets, gamma=2.0):
    N = logits.shape[0]

    # 1. Numerically stable log-softmax
    log_probs = F.log_softmax(logits, dim=1)

    # 2. Extract log probability of true class
    log_pt = log_probs[torch.arange(N, device=logits.device), targets]

    # 3. Get probability of true class
    pt = torch.exp(log_pt)

    # 4. Compute focusing factor
    factor = (1 - pt) ** gamma

    # 5. Compute focal loss
    losses = -factor * log_pt

    return losses.mean()