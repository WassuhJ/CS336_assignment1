import torch

def softmax(x, dim: int = -1):
    x_max = torch.max(x, dim=dim, keepdim=True).values
    x_exp = torch.exp(x - x_max)
    exp_sum = torch.sum(x_exp, dim=dim, keepdim=True)
    return x_exp / exp_sum


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)

def scaled_dot_product_attention(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor = None
) -> torch.Tensor:
    d_k = Q.size(-1)
    scores = (Q @ K.transpose(-2, -1)) / (d_k ** 0.5)
    if mask is not None:
        scores = scores.masked_fill(~mask, -1e9)
    attn = softmax(scores, dim=-1)
    return attn @ V

def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits_max = torch.max(logits, dim=-1, keepdim=True).values
    log_sum_exp = logits_max + torch.log(torch.sum(torch.exp(logits - logits_max), dim=-1, keepdim=True))
    log_probs = logits - log_sum_exp
    return -torch.mean(log_probs[torch.arange(log_probs.size(0)), targets])