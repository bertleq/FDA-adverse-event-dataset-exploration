import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class DifferentialAttention(nn.Module):
    def __init__(self, dim, num_heads=8, lambda_init=0.8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scaling = self.head_dim ** -0.5
        
        # We need two sets of Q and K for the difference
        # V is shared (commonly) or separate. Let's use shared V for efficiency unless specified.
        # The paper "Differential Transformer" suggests separate Q, K maps.
        
        self.q1 = nn.Linear(dim, dim, bias=False)
        self.k1 = nn.Linear(dim, dim, bias=False)
        self.q2 = nn.Linear(dim, dim, bias=False)
        self.k2 = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        
        self.out_proj = nn.Linear(dim, dim, bias=False)
        
        # Learnable lambda
        self.lambda_q1 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0,std=0.1))
        self.lambda_k1 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0,std=0.1))
        self.lambda_q2 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0,std=0.1))
        self.lambda_k2 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0,std=0.1))

        # Simple scalar lambda for difference
        self.lambda_diff = nn.Parameter(torch.tensor(lambda_init))

    def forward(self, x, mask=None):
        b, s, d = x.shape
        
        q1 = self.q1(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k1 = self.k1(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        q2 = self.q2(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k2 = self.k2(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention 1
        attn1 = (q1 @ k1.transpose(-2, -1)) * self.scaling
        if mask is not None:
            attn1 = attn1.masked_fill(mask == 0, float('-inf'))
        attn1 = F.softmax(attn1, dim=-1)
        
        # Attention 2
        attn2 = (q2 @ k2.transpose(-2, -1)) * self.scaling
        if mask is not None:
            attn2 = attn2.masked_fill(mask == 0, float('-inf'))
        attn2 = F.softmax(attn2, dim=-1)
        
        # Differential Attention: A = A1 - lambda * A2
        attn_diff = attn1 - self.lambda_diff * attn2
        
        out = (attn_diff @ v).transpose(1, 2).reshape(b, s, d)
        return self.out_proj(out)

class DiffTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.RMSNorm(dim)
        self.attn = DifferentialAttention(dim, num_heads)
        self.norm2 = nn.RMSNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )
        
    def forward(self, x, mask=None):
        x = x + self.attn(self.norm1(x), mask)
        x = x + self.mlp(self.norm2(x))
        return x
