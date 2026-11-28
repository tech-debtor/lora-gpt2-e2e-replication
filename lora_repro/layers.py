"""LoRA layers: h = W0 x + (alpha / r) * B A x, with W0 frozen, A random and B zero at init."""
import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """LoRA wrapper for a standard ``nn.Linear`` (weight stored as (out, in))."""

    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 32, dropout: float = 0.0):
        super().__init__()
        if r <= 0:
            raise ValueError("rank r must be positive")
        self.base, self.r, self.alpha, self.scale = base, r, alpha, alpha / r
        for p in self.base.parameters():
            p.requires_grad = False

        like = dict(device=base.weight.device, dtype=base.weight.dtype)
        self.A = nn.Parameter(torch.empty(r, base.in_features, **like))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, **like))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False

    def forward(self, x):
        out = self.base(x)
        if not self.merged:
            out = out + (self.dropout(x) @ self.A.T @ self.B.T) * self.scale
        return out

    @torch.no_grad()
    def merge(self):
        if not self.merged:
            self.base.weight += (self.B @ self.A) * self.scale
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.base.weight -= (self.B @ self.A) * self.scale
            self.merged = False

    def extra_repr(self):
        return f"in={self.base.in_features}, out={self.base.out_features}, r={self.r}, alpha={self.alpha}"


class LoRAQKV(nn.Module):
    """LoRA for GPT-2's fused attention projection ``c_attn``, adapting W_q and W_v only.

    Hugging Face GPT-2 computes [Q | K | V] = x W + b with a single ``Conv1D`` whose weight is
    stored as (in, 3d), i.e. transposed relative to ``nn.Linear``. The low-rank update is added to
    the Q and V slices of the output; K is left unchanged, as in the paper.
    """

    def __init__(self, c_attn, r: int = 4, alpha: float = 32, dropout: float = 0.0):
        super().__init__()
        self.base = c_attn
        for p in self.base.parameters():
            p.requires_grad = False

        d_in, d_out3 = self.base.weight.shape
        if d_out3 % 3 != 0:
            raise ValueError("c_attn output width must be 3 * d_model")
        self.d = d_out3 // 3
        self.r, self.alpha, self.scale = r, alpha, alpha / r

        like = dict(device=self.base.weight.device, dtype=self.base.weight.dtype)
        self.A_q = nn.Parameter(torch.empty(r, d_in, **like))
        self.B_q = nn.Parameter(torch.zeros(self.d, r, **like))
        self.A_v = nn.Parameter(torch.empty(r, d_in, **like))
        self.B_v = nn.Parameter(torch.zeros(self.d, r, **like))
        nn.init.kaiming_uniform_(self.A_q, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.A_v, a=math.sqrt(5))

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False

    def forward(self, x):
        qkv = self.base(x)
        if self.merged:
            return qkv
        x_d = self.dropout(x)
        dq = (x_d @ self.A_q.T @ self.B_q.T) * self.scale
        dv = (x_d @ self.A_v.T @ self.B_v.T) * self.scale
        return qkv + torch.cat([dq, torch.zeros_like(dq), dv], dim=-1)

    def delta_weight(self):
        """Full (in, 3d) update in Conv1D layout; B @ A is (out, in), hence the transpose."""
        dq = (self.B_q @ self.A_q).T * self.scale
        dv = (self.B_v @ self.A_v).T * self.scale
        return torch.cat([dq, torch.zeros_like(dq), dv], dim=1)

    @torch.no_grad()
    def merge(self):
        if not self.merged:
            self.base.weight += self.delta_weight()
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.base.weight -= self.delta_weight()
            self.merged = False

    def extra_repr(self):
        return f"d={self.d}, r={self.r}, alpha={self.alpha}, adapts=Q,V"
