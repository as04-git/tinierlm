#!/usr/bin/env python
"""
Speed Demon v2: aggressive CPU inference optimization.
Mandated: embed_dim=128, n_layers=2, n_heads=4.

Key insight from v1: model is so tiny (~230K params) that kernel launch and
Python dispatch overhead dominate. Optimize for overhead, not FLOPs.

Strategies:
  1. Mega-batching (fuse all val into 2-3 batches)
  2. Linear attention (no softmax/exp)
  3. ReLU attention (cheap nonlinearity instead of softmax)
  4. torch.jit.script
  5. torch.jit.trace (static graph, maximum fusion)
  6. Fused model (inline everything, minimal module overhead)
  7. float16 (halve memory bandwidth)
  8. All combinations of above
"""
import time, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as torch_data
import tokenizers, datasets, huggingface_hub

REPO_ID = "ChemCogLab/tinier_stories"
TOKENIZER_FILE = "tinier_stories_bpe_512.json"
MAX_SEQ_LENGTH = 196; VOCAB_SIZE = 512; SEQ = MAX_SEQ_LENGTH - 1
DEVICE = torch.device("cpu")

tokenizer_path = huggingface_hub.hf_hub_download(repo_id=REPO_ID, filename=TOKENIZER_FILE, repo_type="dataset")
tokenizer = tokenizers.Tokenizer.from_file(tokenizer_path)
PAD_ID = tokenizer.token_to_id("[PAD]"); BOS_ID = tokenizer.token_to_id("[BOS]")
ds = datasets.load_dataset(REPO_ID)
ds['train'] = ds['train'].select(range(150000))

def create_loaders(dataset, batch_size=128, max_len=196):
    def collate(batch):
        ids = []
        for item in batch: ids.append(BOS_ID); ids.extend(item['ids'])
        n = len(ids) // max_len
        if n == 0: ids += [PAD_ID]*(max_len-len(ids)); n = 1
        c = torch.tensor(ids[:n*max_len], dtype=torch.long).view(n, max_len)
        return c[:,:-1], c[:,1:]
    return tuple(torch_data.DataLoader(dataset[s], batch_size=batch_size,
        shuffle=(s=='train'), collate_fn=collate, drop_last=(s=='train'))
        for s in ['train','validation','test'])

# ===========================================================================
# Model variants
# ===========================================================================

# --- V1: Standard (baseline) ---
class StdAttn(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.h=h; self.hd=d//h
        self.qkv=nn.Linear(d,3*d,bias=False); self.out=nn.Linear(d,d,bias=False)
    def forward(self, x):
        B,T,C=x.size()
        qkv=self.qkv(x).reshape(B,T,3,self.h,self.hd).permute(2,0,3,1,4)
        q,k,v=qkv.unbind(0)
        return self.out(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).contiguous().reshape(B,T,C))

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__(); self.eps=eps; self.weight=nn.Parameter(torch.ones(d))
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+self.eps) * self.weight

class StdBlock(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1=RMSNorm(d); self.attn=StdAttn(d,h); self.ln2=RMSNorm(d)
        self.mlp=nn.Sequential(nn.Linear(d,4*d,bias=False),nn.GELU(),nn.Linear(4*d,d,bias=False))
    def forward(self, x):
        x = x + self.attn(self.ln1(x)); x = x + self.mlp(self.ln2(x)); return x

class StdModel(nn.Module):
    def __init__(self, d=128, h=4, n=2):
        super().__init__()
        self.wte=nn.Embedding(VOCAB_SIZE,d)
        self.wpe=nn.Parameter(torch.zeros(1,SEQ,d)); nn.init.normal_(self.wpe,std=0.02)
        self.blocks=nn.ModuleList([StdBlock(d,h) for _ in range(n)])
        self.ln_f=RMSNorm(d); self.lm_head=nn.Linear(d,VOCAB_SIZE,bias=False)
        self.lm_head.weight=self.wte.weight
    def forward(self, idx):
        B,T=idx.size(); x=self.wte(idx)+self.wpe[:,:T,:]
        for b in self.blocks: x=b(x)
        return self.lm_head(self.ln_f(x))

# --- V2: ReLU attention (replace softmax with ReLU, no exp()) ---
class ReLUAttn(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.h=h; self.hd=d//h; self.scale=self.hd**-0.5
        self.qkv=nn.Linear(d,3*d,bias=False); self.out=nn.Linear(d,d,bias=False)
    def forward(self, x):
        B,T,C=x.size()
        qkv=self.qkv(x).reshape(B,T,3,self.h,self.hd).permute(2,0,3,1,4)
        q,k,v=qkv.unbind(0)
        # ReLU attention: relu(QK^T) instead of softmax(QK^T/sqrt(d))
        attn = F.relu(q @ k.transpose(-2,-1) * self.scale)
        # Causal mask
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        attn = attn.masked_fill(mask, 0.0)
        # Normalize so rows sum to ~1 (avoid magnitude explosion)
        attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-6)
        y = attn @ v
        return self.out(y.transpose(1,2).contiguous().reshape(B,T,C))

# --- V3: No-softmax linear attention (just QK^T @ V with causal mask, normalized) ---
class LinearAttn(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.h=h; self.hd=d//h; self.scale=self.hd**-0.5
        self.qkv=nn.Linear(d,3*d,bias=False); self.out=nn.Linear(d,d,bias=False)
    def forward(self, x):
        B,T,C=x.size()
        qkv=self.qkv(x).reshape(B,T,3,self.h,self.hd).permute(2,0,3,1,4)
        q,k,v=qkv.unbind(0)
        # ELU+1 kernel for linear attention (Katharopoulos et al. 2020)
        q = F.elu(q) + 1; k = F.elu(k) + 1
        # Causal linear attention via cumulative sum
        # kv = cumsum(k^T v), z = cumsum(k), then output = (q @ kv) / (q @ z)
        kv = torch.cumsum(k.unsqueeze(-1) * v.unsqueeze(-2), dim=2)  # B,H,T,D,D
        z = torch.cumsum(k, dim=2)  # B,H,T,D
        num = (q.unsqueeze(-2) @ kv).squeeze(-2)  # B,H,T,D
        denom = (q * z).sum(dim=-1, keepdim=True) + 1e-6
        y = num / denom
        return self.out(y.transpose(1,2).contiguous().reshape(B,T,C))

# --- Build model from attention variant ---
class FlexBlock(nn.Module):
    def __init__(self, d, h, attn_cls, mlp_mult=4, use_norm=True, act='gelu'):
        super().__init__()
        self.use_norm = use_norm
        if use_norm:
            self.ln1=RMSNorm(d); self.ln2=RMSNorm(d)
        self.attn = attn_cls(d, h)
        act_fn = nn.ReLU() if act == 'relu' else nn.GELU()
        self.mlp=nn.Sequential(nn.Linear(d, mlp_mult*d, bias=False), act_fn,
                               nn.Linear(mlp_mult*d, d, bias=False))
    def forward(self, x):
        if self.use_norm:
            x = x + self.attn(self.ln1(x)); x = x + self.mlp(self.ln2(x))
        else:
            x = x + self.attn(x); x = x + self.mlp(x)
        return x

class FlexModel(nn.Module):
    def __init__(self, d=128, h=4, n=2, attn_cls=StdAttn, mlp_mult=4,
                 use_norm=True, use_final_norm=True, act='gelu'):
        super().__init__()
        self.wte=nn.Embedding(VOCAB_SIZE,d)
        self.wpe=nn.Parameter(torch.zeros(1,SEQ,d)); nn.init.normal_(self.wpe,std=0.02)
        self.blocks=nn.ModuleList([FlexBlock(d,h,attn_cls,mlp_mult,use_norm,act) for _ in range(n)])
        self.use_final_norm = use_final_norm
        if use_final_norm: self.ln_f=RMSNorm(d)
        self.lm_head=nn.Linear(d,VOCAB_SIZE,bias=False)
        self.lm_head.weight=self.wte.weight
    def forward(self, idx):
        B,T=idx.size(); x=self.wte(idx)+self.wpe[:,:T,:]
        for b in self.blocks: x=b(x)
        if self.use_final_norm: x = self.ln_f(x)
        return self.lm_head(x)

# ===========================================================================
# Benchmark
# ===========================================================================
def preload_val(bs):
    _, vl, _ = create_loaders(ds, batch_size=bs)
    return [x.to(DEVICE).contiguous() for x, _ in vl]

def bench(model_or_fn, batches, warmup=5, is_fn=False):
    if not is_fn:
        model_or_fn.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            if is_fn: model_or_fn(batches[0])
            else: model_or_fn(batches[0])
        start = time.perf_counter()
        for b in batches:
            if is_fn: model_or_fn(b)
            else: model_or_fn(b)
        return time.perf_counter() - start

# ===========================================================================
# Run
# ===========================================================================
import multiprocessing
n_cores = multiprocessing.cpu_count()
print(f"CPU cores: {n_cores}")

# Quick thread test
best_t, best_n = float('inf'), 2
for nt in [1, 2, 4]:
    if nt > n_cores: continue
    torch.set_num_threads(nt)
    m = StdModel(); batches = preload_val(64)
    t = bench(m, batches)
    print(f"  Threads={nt}: {t:.2f}s")
    if t < best_t: best_t, best_n = t, nt
torch.set_num_threads(best_n)
print(f"Using {best_n} threads\n")

results = {}

# --- Model configs to test ---
CONFIGS = [
    # (name, attn_cls, mlp_mult, use_norm, use_final_norm, act)
    ("std_gelu_4x",     StdAttn,   4, True,  True,  'gelu'),
    ("std_relu_4x",     StdAttn,   4, True,  True,  'relu'),
    ("std_relu_2x",     StdAttn,   2, True,  True,  'relu'),
    ("std_relu_2x_nn",  StdAttn,   2, False, False, 'relu'),  # no norms at all
    ("relu_attn_4x",    ReLUAttn,  4, True,  True,  'relu'),
    ("relu_attn_2x",    ReLUAttn,  2, True,  True,  'relu'),
    ("relu_attn_2x_nn", ReLUAttn,  2, False, False, 'relu'),
    ("lin_attn_2x_nn",  LinearAttn,2, False, False, 'relu'),
]

# --- Batch strategies ---
batches_64 = preload_val(64)
batches_128 = preload_val(128)
batches_256 = preload_val(256)
batches_512 = preload_val(512)

BATCH_CONFIGS = [
    ("bs64",  batches_64),
    ("bs128", batches_128),
    ("bs256", batches_256),
    ("bs512", batches_512),
]

for cfg_name, attn_cls, mlp_mult, use_norm, use_fn, act in CONFIGS:
    print(f"\n{'='*60}\n  {cfg_name}\n{'='*60}")

    for bs_name, batches in BATCH_CONFIGS:
        tag = f"{cfg_name}_{bs_name}"

        # Vanilla
        model = FlexModel(attn_cls=attn_cls, mlp_mult=mlp_mult,
                          use_norm=use_norm, use_final_norm=use_fn, act=act)
        t = bench(model, batches)
        results[f'{tag}_vanilla'] = t
        print(f"  {bs_name} vanilla:  {t:.2f}s")

        # torch.compile
        model = FlexModel(attn_cls=attn_cls, mlp_mult=mlp_mult,
                          use_norm=use_norm, use_final_norm=use_fn, act=act)
        try:
            model = torch.compile(model, mode="reduce-overhead")
            t = bench(model, batches)
            results[f'{tag}_compile'] = t
            print(f"  {bs_name} compile:  {t:.2f}s")
        except:
            print(f"  {bs_name} compile:  FAILED")

        # torch.jit.trace (static shapes — maximum fusion)
        model = FlexModel(attn_cls=attn_cls, mlp_mult=mlp_mult,
                          use_norm=use_norm, use_final_norm=use_fn, act=act)
        model.eval()
        try:
            with torch.inference_mode():
                traced = torch.jit.trace(model, batches[0])
                traced = torch.jit.freeze(traced)
                # Warmup the optimized graph
                for _ in range(3): traced(batches[0])
            t = bench(traced, batches)
            results[f'{tag}_traced'] = t
            print(f"  {bs_name} traced:   {t:.2f}s")
        except Exception as e:
            print(f"  {bs_name} traced:   FAILED ({e})")

        # int8 quantized
        model = FlexModel(attn_cls=attn_cls, mlp_mult=mlp_mult,
                          use_norm=use_norm, use_final_norm=use_fn, act=act)
        model = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
        t = bench(model, batches)
        results[f'{tag}_int8'] = t
        print(f"  {bs_name} int8:     {t:.2f}s")

        # jit.trace + int8
        model = FlexModel(attn_cls=attn_cls, mlp_mult=mlp_mult,
                          use_norm=use_norm, use_final_norm=use_fn, act=act)
        model = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
        model.eval()
        try:
            with torch.inference_mode():
                traced = torch.jit.trace(model, batches[0])
                traced = torch.jit.freeze(traced)
                for _ in range(3): traced(batches[0])
            t = bench(traced, batches)
            results[f'{tag}_traced_int8'] = t
            print(f"  {bs_name} tr+int8:  {t:.2f}s")
        except Exception as e:
            print(f"  {bs_name} tr+int8:  FAILED ({e})")

# ===========================================================================
# SUMMARY — top 20
# ===========================================================================
print("\n" + "="*60)
print("  SPEED DEMON v2 — TOP 20")
print("="*60)
sorted_results = sorted(results.items(), key=lambda x: x[1])
for i, (k, v) in enumerate(sorted_results[:20]):
    marker = " <<<" if i == 0 else ""
    print(f"  {i+1:>2}. {k:<45} {v:>7.2f}s{marker}")

best_key, best_time = sorted_results[0]
print(f"\n  WINNER: {best_key} = {best_time:.2f}s")
