import torch
from torch import nn
import math
import cs336_basics.nn_utils as nn_utils

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.weight = nn.Parameter(torch.empty(out_features, in_features, **factory_kwargs))
        sigma = math.sqrt(2.0 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, std=sigma, a=-3*sigma, b=3*sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T
    

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.weight = nn.Parameter(torch.randn(num_embeddings, embedding_dim, **factory_kwargs))
        nn.init.trunc_normal_(self.weight, std=1, a=-3, b=3)
    
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]
    

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(nn_utils.silu(self.w1(x)) * self.w3(x))
    
    
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, **factory_kwargs))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(torch.pow(x, 2), dim=-1, keepdim=True) + self.eps)
        return self.weight * x / rms
    

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.d_k = d_k
        inv_freq = 1.0 / (theta ** (torch.arange(0, d_k, 2).float() / d_k))
        t = torch.arange(max_seq_len)
        freqs = torch.outer(t, inv_freq)        # t为行，inv_freq为列
        self.register_buffer("cos", freqs.cos()) # [max_seq_len, d_k/2]
        self.register_buffer("sin", freqs.sin()) # [max_seq_len, d_k/2]
        
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, d]
        cos = self.cos[token_positions].unsqueeze(0)      
        sin = self.sin[token_positions].unsqueeze(0)      
             
        x1 = x[..., 0::2]                    
        x2 = x[..., 1::2]                    
        x_left  = x1 * cos - x2 * sin
        x_right = x1 * sin + x2 * cos
        x_out = torch.stack([x_left, x_right], dim=-1)
        x_out = x_out.flatten(-2)
        return x_out


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.num_heads = num_heads
        self.d_model = d_model
        self.head_dim = d_model // num_heads
        self.q_proj = Linear(d_model, d_model, **factory_kwargs)
        self.k_proj = Linear(d_model, d_model, **factory_kwargs)
        self.v_proj = Linear(d_model, d_model, **factory_kwargs)
        self.output_proj = Linear(d_model, d_model, **factory_kwargs)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # x: [batch, seq_len, d_model]
        bs, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(bs, seq_len, self.num_heads, -1).transpose(-2, -3)
        k = self.k_proj(x).reshape(bs, seq_len, self.num_heads, -1).transpose(-2, -3)
        v = self.v_proj(x).reshape(bs, seq_len, self.num_heads, -1).transpose(-2, -3)
        
        attn_output = nn_utils.scaled_dot_product_attention(q, k, v, mask=mask)
        attn_output = attn_output.transpose(-2, -3).contiguous().reshape(bs, seq_len, -1)
        return self.output_proj(attn_output)

class MultiHeadAttentionWithRoPE(nn.Module):
    def __init__(self, d_model: int, num_heads: int, max_seq_len: int, theta: float, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.num_heads = num_heads
        self.d_model = d_model
        self.head_dim = d_model // num_heads
        self.q_proj = Linear(d_model, d_model, **factory_kwargs)
        self.k_proj = Linear(d_model, d_model, **factory_kwargs)
        self.v_proj = Linear(d_model, d_model, **factory_kwargs)
        self.output_proj = Linear(d_model, d_model, **factory_kwargs)
        self.rope = RotaryPositionalEmbedding(theta, self.head_dim, max_seq_len, **factory_kwargs)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None, token_positions: torch.Tensor = None) -> torch.Tensor:
        # x: [batch, seq_len, d_model]
        bs, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(bs, seq_len, self.num_heads, -1).transpose(-2, -3)
        k = self.k_proj(x).reshape(bs, seq_len, self.num_heads, -1).transpose(-2, -3)
        v = self.v_proj(x).reshape(bs, seq_len, self.num_heads, -1).transpose(-2, -3)
        
        q = self.rope(q, token_positions)
        k = self.rope(k, token_positions)

        attn_output = nn_utils.scaled_dot_product_attention(q, k, v, mask=mask)
        attn_output = attn_output.transpose(-2, -3).contiguous().reshape(bs, seq_len, -1)
        return self.output_proj(attn_output)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, max_seq_len: int, theta: float, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        
        self.ln1 = RMSNorm(d_model, **factory_kwargs)
        self.ln2 = RMSNorm(d_model, **factory_kwargs)
        self.attn = MultiHeadAttentionWithRoPE(d_model, num_heads, max_seq_len, theta, **factory_kwargs)
        self.ffn = SwiGLU(d_model, d_ff, **factory_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, d_model]
        bs, seq_len, _ = x.shape
        mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool)).unsqueeze(0).unsqueeze(0) 
        token_positions = torch.arange(seq_len, device=x.device).unsqueeze(0)

        # 这里残差链接的x不需要norm
        attn_output = self.attn(self.ln1(x), mask=mask, token_positions=token_positions)
        x = x + attn_output
        ffn_output = self.ffn(self.ln2(x))
        x = x + ffn_output
        return x

class TransformerLM(nn.Module):
    def __init__(self, 
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        device=None,
        dtype=None
    ):
        super().__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        
        self.token_embeddings = nn.Embedding(vocab_size, d_model, **factory_kwargs)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, context_length, rope_theta, **factory_kwargs) 
            for _ in range(num_layers)
        ])
        self.ln_final = RMSNorm(d_model, **factory_kwargs)
        self.lm_head = Linear(d_model, vocab_size, **factory_kwargs)

    def forward(self, in_indices: torch.Tensor) -> torch.Tensor:
        # token_ids: [batch, seq_len]
        x = self.token_embeddings(in_indices)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        x = self.lm_head(x)
        return x

