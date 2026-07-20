"""
TinierLM: a small decoder-only transformer for byte-budgeted language modelling.

The headline configuration is a 4,979,072-parameter model (d=224, 4 heads,
8 layers) trained on TinyStories under a hard 30M-token budget. Design choices
that survived ablation (see the repository README) are all reflected here:

  - RMSNorm instead of LayerNorm (pre-norm blocks)
  - Fused QKV projection, no biases anywhere
  - F.scaled_dot_product_attention with a causal mask
  - Weight tying between the token embedding and the output head
  - Learnable absolute positional embeddings
  - Logit soft-capping (the single largest perplexity win in the sweep)
  - Optional Exclusive Self-Attention (XSA): remove, from each attention
    output, its component along the (normalised) value direction. Costs no
    parameters and gave a small but consistent improvement at this scale.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Attn(nn.Module):
    """Multi-head causal self-attention with a fused QKV projection.

    When ``use_xsa`` is set, the attention output has its component along the
    normalised value direction subtracted off (Exclusive Self-Attention).
    """

    def __init__(self, d, h, use_xsa=False):
        super().__init__()
        self.h = h
        self.hd = d // h
        self.use_xsa = use_xsa
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.qkv(x).reshape(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.use_xsa:
            vn = F.normalize(v, dim=-1)
            y = y - (y * vn).sum(dim=-1, keepdim=True) * vn
        return self.out(y.transpose(1, 2).contiguous().reshape(B, T, C))


class Block(nn.Module):
    def __init__(self, d, h, use_xsa=False):
        super().__init__()
        self.ln1 = RMSNorm(d)
        self.attn = Attn(d, h, use_xsa)
        self.ln2 = RMSNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d, bias=False), nn.GELU(), nn.Linear(4 * d, d, bias=False)
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinierLM(nn.Module):
    def __init__(self, vocab=512, seq=195, d=224, h=4, n=8, softcap=15.0, use_xsa=False):
        super().__init__()
        self.softcap = softcap
        self.wte = nn.Embedding(vocab, d)
        self.wpe = nn.Parameter(torch.zeros(1, seq, d))
        nn.init.normal_(self.wpe, std=0.02)
        self.blocks = nn.ModuleList([Block(d, h, use_xsa) for _ in range(n)])
        self.ln_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.wte.weight  # weight tying

    def forward(self, idx):
        B, T = idx.size()
        x = self.wte(idx) + self.wpe[:, :T, :]
        for b in self.blocks:
            x = b(x)
        logits = self.lm_head(self.ln_f(x))
        if self.softcap > 0:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits


def count_params(m):
    """Trainable parameter count, deduplicating tied weights."""
    return sum(p.numel() for p in set(m.parameters()) if p.requires_grad)
