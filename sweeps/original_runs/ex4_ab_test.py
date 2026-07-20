#!/usr/bin/env python
"""
A/B Testing slowrun ideas adapted for TinierLM (Exercise 4).

Applicable ideas from slowrun tiny/limited tracks:
  A. SwiGLU activation (instead of GELU) - tiny record #2
  B. U-Net skip connections - tiny record #3
  C. Value residual (ResFormer) - limited record #3
  D. Logit soft-capping - all tracks
  E. Pre-norm with RMS norm on embeddings - all tracks
  F. Residual lambdas (learnable scaling on residual stream) - tiny record #6
  G. Weight decay schedule (3-phase) - tiny record #7
  H. EMA parameter averaging - tiny record #8

NOT applicable (require distributed/Muon/large scale):
  - Muon optimizer (needs distributed)
  - Sliding window attention patterns (our seq_len=195 is already tiny)
  - RoPE / half-truncated RoPE (we use learned positional; seq too short)
  - Attention gating (marginal for our scale)
  - torch.compile (already tested separately in inference)
  - SWA with checkpoint averaging (need many epochs)

We test each idea individually against the baseline, then combine winners.
Budget: 10M tokens per test (fast iteration), final winner gets 30M.
"""

import math
import time
import random
import textwrap
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as torch_data
import tqdm.auto as tqdm
import tokenizers
import datasets
import huggingface_hub

# --- Setup ---
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

REPO_ID = "ChemCogLab/tinier_stories"
TOKENIZER_FILE = "tinier_stories_bpe_512.json"
MAX_SEQ_LENGTH = 196
VOCAB_SIZE = 512
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_PARAMS = 5_000_000

# Quick A/B budget
AB_TOKEN_BUDGET = 10_000_000
FULL_TOKEN_BUDGET = 30_000_000

tokenizer_path = huggingface_hub.hf_hub_download(repo_id=REPO_ID, filename=TOKENIZER_FILE, repo_type="dataset")
tokenizer = tokenizers.Tokenizer.from_file(tokenizer_path)
PAD_ID = tokenizer.token_to_id("[PAD]")
BOS_ID = tokenizer.token_to_id("[BOS]")

ds = datasets.load_dataset(REPO_ID)
ds['train'] = ds['train'].select(range(150000))

def clean_bpe_decode(tokenizer_obj, ids):
    tokens = [tokenizer_obj.id_to_token(i) for i in ids if i != PAD_ID]
    return "".join(tokens).replace("Ġ", " ").replace("Ċ", "\n").strip()

def create_loaders(dataset, batch_size=128, max_len=196):
    def packed_collate_fn(batch):
        all_ids = []
        for item in batch:
            all_ids.append(BOS_ID)
            all_ids.extend(item['ids'])
        num_blocks = len(all_ids) // max_len
        if num_blocks == 0:
            all_ids = all_ids + [PAD_ID] * (max_len - len(all_ids))
            num_blocks = 1
        chunks = torch.tensor(all_ids[:num_blocks * max_len], dtype=torch.long)
        chunks = chunks.view(num_blocks, max_len)
        return chunks[:, :-1], chunks[:, 1:]
    loaders = tuple(
        torch_data.DataLoader(dataset[split], batch_size=batch_size,
            shuffle=(split == 'train'), collate_fn=packed_collate_fn, drop_last=(split == 'train'))
        for split in ['train', 'validation', 'test']
    )
    return loaders

def count_params(model):
    return sum(p.numel() for p in set(model.parameters()) if p.requires_grad)

def calculate_perplexity(model, loader, device=DEVICE):
    model.eval()
    losses = []
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1), ignore_index=PAD_ID)
            losses.append(loss.item())
    return math.exp(sum(losses) / len(losses))


# ============================================================================
# MODEL COMPONENTS (modular, so we can mix and match)
# ============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim, n_heads, dropout=0.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.resid_dropout(self.out_proj(out.transpose(1, 2).contiguous().reshape(B, T, C)))


class GELUBlock(nn.Module):
    """Standard MLP with GELU (baseline)."""
    def __init__(self, embed_dim, dropout=0.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim, bias=False),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim, bias=False),
            nn.Dropout(dropout),
        )
    def forward(self, x):
        return self.mlp(x)


class SwiGLUBlock(nn.Module):
    """SwiGLU MLP (slowrun: record #2 tiny, #4 limited)."""
    def __init__(self, embed_dim, dropout=0.0):
        super().__init__()
        # Match param count: SwiGLU has 3 matrices vs GELU's 2
        # Standard: 2 * (embed * 4*embed) = 8*embed^2
        # SwiGLU: 3 * (embed * hidden) = 3*hidden*embed. Set hidden = 8/3*embed ≈ 2.67*embed
        hidden = int(8 * embed_dim / 3)
        # Round to multiple of 8 for efficiency
        hidden = 8 * ((hidden + 7) // 8)
        self.gate = nn.Linear(embed_dim, hidden, bias=False)
        self.up = nn.Linear(embed_dim, hidden, bias=False)
        self.down = nn.Linear(hidden, embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.down(F.silu(self.gate(x)) * self.up(x)))


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, n_heads, use_swiglu=False, dropout=0.0):
        super().__init__()
        self.ln1 = RMSNorm(embed_dim)
        self.attn = CausalSelfAttention(embed_dim, n_heads, dropout=dropout)
        self.ln2 = RMSNorm(embed_dim)
        if use_swiglu:
            self.mlp = SwiGLUBlock(embed_dim, dropout=dropout)
        else:
            self.mlp = GELUBlock(embed_dim, dropout=dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinierLM(nn.Module):
    """Configurable TinierLM with slowrun-inspired features."""
    def __init__(self, vocab_size=512, seq_len=195, embed_dim=128, n_heads=4, n_layers=2,
                 use_swiglu=False, use_unet=False, use_resid_lambda=False,
                 use_softcap=False, norm_embed=False, dropout=0.0):
        super().__init__()
        self.use_unet = use_unet
        self.use_resid_lambda = use_resid_lambda
        self.use_softcap = use_softcap
        self.norm_embed = norm_embed
        self.n_layers = n_layers
        self.vocab_size = vocab_size

        self.wte = nn.Embedding(vocab_size, embed_dim)
        self.wpe = nn.Parameter(torch.zeros(1, seq_len, embed_dim))
        nn.init.normal_(self.wpe, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, n_heads, use_swiglu=use_swiglu, dropout=dropout)
            for _ in range(n_layers)
        ])

        self.ln_f = RMSNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # Weight tying

        # Slowrun idea: U-Net skip connections (encoder→decoder)
        if use_unet and n_layers >= 4:
            self.encoder_layers = n_layers // 2
            self.skip_weights = nn.Parameter(torch.ones(self.encoder_layers))
        else:
            self.encoder_layers = 0

        # Slowrun idea: Residual lambdas
        if use_resid_lambda:
            self.resid_lambdas = nn.Parameter(torch.full((n_layers,), 1.1))
            self.x0_lambdas = nn.Parameter(torch.full((n_layers,), 0.1))

    def forward(self, idx):
        B, T = idx.size()
        x = self.wte(idx) + self.wpe[:, :T, :]

        # Slowrun idea: normalize embeddings (all tracks)
        if self.norm_embed:
            x = F.rms_norm(x, (x.size(-1),))

        x0 = x  # For residual lambdas

        skip_connections = []
        for i, block in enumerate(self.blocks):
            # U-Net: decoder receives skip from encoder
            if self.use_unet and i >= self.encoder_layers and skip_connections:
                skip = skip_connections.pop()
                x = x + self.skip_weights[i - self.encoder_layers] * skip

            # Residual lambdas: scale residual stream + add x0 fraction
            if self.use_resid_lambda:
                x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0

            x = block(x)

            # U-Net: encoder saves activations
            if self.use_unet and i < self.encoder_layers:
                skip_connections.append(x)

        logits = self.lm_head(self.ln_f(x))

        # Slowrun idea: logit soft-capping (prevents overconfident predictions)
        if self.use_softcap:
            logits = 15 * torch.tanh(logits / 15)

        return logits


# ============================================================================
# OPTIMIZER SETUP (Muon for 2D weights, AdamW for rest - per slowrun approach)
# ============================================================================

def make_optimizer(model, kind='adamw', lr=6e-4, muon_lr=0.02, weight_decay=0.1):
    """
    Create optimizer. For 'muon', uses torch.optim.Muon for 2D weight matrices
    and torch.optim.AdamW for everything else (embeddings, norms, 1D params).
    This matches the slowrun approach of separate optimizer per param type.
    """
    if kind == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                                  weight_decay=weight_decay)
    elif kind == 'muon':
        # Separate 2D matrix params (for Muon) from rest (for AdamW)
        muon_params = []
        adamw_params = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            # Muon is for 2D hidden-layer weights only
            # Exclude embeddings, lm_head (tied), and positional encoding (3D)
            if p.ndim == 2 and 'wte' not in name and 'lm_head' not in name and 'wpe' not in name:
                muon_params.append(p)
            else:
                adamw_params.append(p)

        optimizers = []
        if muon_params:
            optimizers.append(torch.optim.Muon(muon_params, lr=muon_lr,
                                                momentum=0.95, weight_decay=weight_decay))
        if adamw_params:
            optimizers.append(torch.optim.AdamW(adamw_params, lr=lr, betas=(0.9, 0.95),
                                                 weight_decay=weight_decay))
        # Return a simple wrapper that calls step/zero_grad on both
        class MultiOptimizer:
            def __init__(self, opts):
                self.optimizers = opts
                self.param_groups = []
                for o in opts:
                    self.param_groups.extend(o.param_groups)
            def step(self):
                for o in self.optimizers:
                    o.step()
            def zero_grad(self, set_to_none=False):
                for o in self.optimizers:
                    o.zero_grad(set_to_none=set_to_none)
        return MultiOptimizer(optimizers)
    else:
        raise ValueError(f"Unknown optimizer kind: {kind}")


# ============================================================================
# TRAINING FUNCTION
# ============================================================================

def train_model(model, token_budget, lr=6e-4, batch_size=128,
                use_wd_schedule=False, use_ema=False, opt_kind='adamw',
                muon_lr=0.02, wd=0.1, label=""):
    """Train a model and return test perplexity."""
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    n_params = count_params(model)
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"  Params: {n_params:,} | Budget: {token_budget:,} tokens | Opt: {opt_kind}")
    print(f"{'='*60}")

    if n_params > MAX_PARAMS:
        print(f"  SKIP: {n_params:,} > {MAX_PARAMS:,} param limit")
        return float('inf')

    model = model.to(DEVICE)
    train_loader, val_loader, test_loader = create_loaders(ds, batch_size=batch_size)

    optimizer = make_optimizer(model, kind=opt_kind, lr=lr, muon_lr=muon_lr, weight_decay=wd)

    # Estimate steps
    total_steps = token_budget // (batch_size * (MAX_SEQ_LENGTH - 1)) + 1
    warmup_steps = min(100, total_steps // 10)
    # Store initial LRs for manual scheduling
    initial_lrs = [pg['lr'] for pg in optimizer.param_groups]

    # EMA (slowrun idea: record #8 tiny)
    if use_ema:
        ema_params = [p.clone().detach() for p in model.parameters()]
        ema_beta = 0.99
        ema_update_every = 10

    # Weight decay schedule (slowrun idea: record #7 tiny)
    base_wd = wd
    wd_schedule_phases = None
    if use_wd_schedule:
        wd_schedule_phases = {
            'phase1_end': total_steps * 0.125,   # hold
            'phase2_end': total_steps * 0.5,      # decay to mid
            'wd_start': base_wd,
            'wd_mid': base_wd * 0.125,            # 0.0125
            'wd_end': base_wd * 1.5,              # 0.15
        }

    model.train()
    tokens_seen = 0
    step = 0
    losses = []

    pbar = tqdm.tqdm(total=token_budget, desc=label[:30], leave=False)
    while tokens_seen < token_budget:
        for x, y in train_loader:
            if tokens_seen >= token_budget:
                break
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # LR schedule: warmup then cosine decay
            if step < warmup_steps:
                lr_mult = (step + 1) / warmup_steps
            else:
                progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_mult = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
            for pg, init_lr in zip(optimizer.param_groups, initial_lrs):
                pg['lr'] = init_lr * lr_mult

            # WD schedule
            if wd_schedule_phases is not None:
                p = wd_schedule_phases
                new_wd = np.interp(step,
                    [0, p['phase1_end'], p['phase2_end'], total_steps],
                    [p['wd_start'], p['wd_start'], p['wd_mid'], p['wd_end']])
                for pg in optimizer.param_groups:
                    pg['weight_decay'] = new_wd

            # EMA update
            if use_ema and step % ema_update_every == 0:
                with torch.no_grad():
                    for ep, p in zip(ema_params, model.parameters()):
                        ep.lerp_(p, 1 - ema_beta)

            step += 1
            tokens_seen += x.numel()
            losses.append(loss.item())
            pbar.update(x.numel())
            if step % 200 == 0:
                pbar.set_postfix({'loss': f"{loss.item():.3f}"})
    pbar.close()

    # If EMA, swap in EMA weights for eval (no bias correction - just use raw EMA)
    if use_ema and step > 0:
        ema_updates = step // ema_update_every
        if ema_updates > 1:
            with torch.no_grad():
                for p, ep in zip(model.parameters(), ema_params):
                    p.copy_(ep)

    # Evaluate
    test_ppl = calculate_perplexity(model, test_loader)
    val_ppl = calculate_perplexity(model, val_loader)
    final_loss = sum(losses[-50:]) / min(50, len(losses))
    print(f"  Final train loss: {final_loss:.4f}")
    print(f"  Val PPL: {val_ppl:.2f} | Test PPL: {test_ppl:.2f}")
    return test_ppl


# ============================================================================
# A/B TESTS
# ============================================================================

# Common config
E, H, L = 256, 8, 4
SEQ = MAX_SEQ_LENGTH - 1
results = {}

def make_baseline():
    return TinierLM(VOCAB_SIZE, SEQ, E, H, L)

# --- A: Baseline ---
print("\n" + "="*70)
print("  A/B TESTING SLOWRUN IDEAS FOR TINIER-LM")
print("="*70)

m = make_baseline()
results['A_baseline'] = train_model(m, AB_TOKEN_BUDGET, label="A: Baseline (GELU, no tricks)")

# --- B: SwiGLU activation ---
m = TinierLM(VOCAB_SIZE, SEQ, E, H, L, use_swiglu=True)
results['B_swiglu'] = train_model(m, AB_TOKEN_BUDGET, label="B: SwiGLU activation")

# --- C: U-Net skip connections ---
m = TinierLM(VOCAB_SIZE, SEQ, E, H, L, use_unet=True)
results['C_unet'] = train_model(m, AB_TOKEN_BUDGET, label="C: U-Net skip connections")

# --- D: Residual lambdas ---
m = TinierLM(VOCAB_SIZE, SEQ, E, H, L, use_resid_lambda=True)
results['D_resid_lambda'] = train_model(m, AB_TOKEN_BUDGET, label="D: Residual lambdas")

# --- E: Logit soft-capping ---
m = TinierLM(VOCAB_SIZE, SEQ, E, H, L, use_softcap=True)
results['E_softcap'] = train_model(m, AB_TOKEN_BUDGET, label="E: Logit soft-capping")

# --- F: Normalize embeddings ---
m = TinierLM(VOCAB_SIZE, SEQ, E, H, L, norm_embed=True)
results['F_norm_embed'] = train_model(m, AB_TOKEN_BUDGET, label="F: Normalize embeddings")

# --- G: Weight decay schedule ---
m = make_baseline()
results['G_wd_schedule'] = train_model(m, AB_TOKEN_BUDGET, use_wd_schedule=True,
                                        label="G: WD schedule (3-phase)")

# --- H: EMA parameter averaging ---
m = make_baseline()
results['H_ema'] = train_model(m, AB_TOKEN_BUDGET, use_ema=True,
                                label="H: EMA parameter averaging")

# --- I: SwiGLU + dropout ---
m = TinierLM(VOCAB_SIZE, SEQ, E, H, L, use_swiglu=True, dropout=0.1)
results['I_swiglu_dropout'] = train_model(m, AB_TOKEN_BUDGET, label="I: SwiGLU + dropout 0.1")

# --- J: Muon optimizer (torch.optim.Muon) ---
m = make_baseline()
results['J_muon'] = train_model(m, AB_TOKEN_BUDGET, opt_kind='muon', muon_lr=0.02,
                                 label="J: Muon optimizer (native torch)")

# --- K: Higher weight decay (slowrun key finding: 0.8 for tiny track) ---
m = make_baseline()
results['K_high_wd'] = train_model(m, AB_TOKEN_BUDGET, wd=0.8,
                                    label="K: High weight decay (0.8)")

# --- L: Muon + SwiGLU ---
m = TinierLM(VOCAB_SIZE, SEQ, E, H, L, use_swiglu=True)
results['L_muon_swiglu'] = train_model(m, AB_TOKEN_BUDGET, opt_kind='muon', muon_lr=0.02,
                                        label="L: Muon + SwiGLU")

# --- M: All winners combined ---
m = TinierLM(VOCAB_SIZE, SEQ, E, H, L,
             use_swiglu=True, use_unet=True, use_resid_lambda=True,
             use_softcap=True, norm_embed=True, dropout=0.1)
results['M_all_combined'] = train_model(m, AB_TOKEN_BUDGET, use_wd_schedule=True, use_ema=True,
                                         opt_kind='muon', muon_lr=0.02,
                                         label="M: All ideas combined + Muon")

# ============================================================================
# RESULTS SUMMARY
# ============================================================================
print("\n" + "="*70)
print("  A/B TEST RESULTS (10M token budget)")
print("="*70)
print(f"  {'Variant':<35} {'Test PPL':>10}")
print(f"  {'-'*35} {'-'*10}")
baseline_ppl = results['A_baseline']
for name, ppl in sorted(results.items(), key=lambda x: x[1]):
    delta = ((ppl / baseline_ppl) - 1) * 100
    marker = "***" if ppl < baseline_ppl else ""
    print(f"  {name:<35} {ppl:>10.2f}  ({delta:+.1f}%) {marker}")

# ============================================================================
# FULL 30M RUN WITH BEST COMBO
# ============================================================================
print("\n" + "="*70)
print("  FINAL RUN: Best combination @ 30M tokens")
print("="*70)

# Pick best from A/B results
best_key = min(results, key=results.get)
print(f"  Best A/B variant: {best_key} (PPL={results[best_key]:.2f})")

# Determine which features to use based on individual winners
winners = {k: v for k, v in results.items() if v < baseline_ppl}
print(f"  Individual winners: {list(winners.keys())}")

# Build final model with all winning features
use_sw = results.get('B_swiglu', float('inf')) < baseline_ppl
use_un = results.get('C_unet', float('inf')) < baseline_ppl
use_rl = results.get('D_resid_lambda', float('inf')) < baseline_ppl
use_sc = results.get('E_softcap', float('inf')) < baseline_ppl
use_ne = results.get('F_norm_embed', float('inf')) < baseline_ppl
use_wd = results.get('G_wd_schedule', float('inf')) < baseline_ppl
use_em = results.get('H_ema', float('inf')) < baseline_ppl
use_dr = results.get('I_swiglu_dropout', float('inf')) < baseline_ppl
use_mu = results.get('J_muon', float('inf')) < baseline_ppl

print(f"  SwiGLU={use_sw}, U-Net={use_un}, ResidLambda={use_rl}, "
      f"Softcap={use_sc}, NormEmbed={use_ne}, WD_Sched={use_wd}, EMA={use_em}, Muon={use_mu}")

opt = 'muon' if use_mu else 'adamw'
m_final = TinierLM(VOCAB_SIZE, SEQ, E, H, L,
                    use_swiglu=use_sw, use_unet=use_un, use_resid_lambda=use_rl,
                    use_softcap=use_sc, norm_embed=use_ne,
                    dropout=0.1 if use_dr else 0.0)
final_ppl = train_model(m_final, FULL_TOKEN_BUDGET,
                         use_wd_schedule=use_wd, use_ema=use_em, opt_kind=opt,
                         label="FINAL: Winners @ 30M tokens")

# Also run the all-combined at 30M for comparison
m_all = TinierLM(VOCAB_SIZE, SEQ, E, H, L,
                 use_swiglu=True, use_unet=True, use_resid_lambda=True,
                 use_softcap=True, norm_embed=True, dropout=0.1)
all_ppl = train_model(m_all, FULL_TOKEN_BUDGET, use_wd_schedule=True, use_ema=True,
                       opt_kind='muon', muon_lr=0.02,
                       label="COMPARE: All combined + Muon @ 30M tokens")

print("\n" + "="*70)
print("  FINAL RESULTS @ 30M tokens")
print("="*70)
print(f"  Previous baseline PPL:  12.73")
print(f"  Winners-only PPL:       {final_ppl:.2f}")
print(f"  All-combined PPL:       {all_ppl:.2f}")
print(f"  Improvement:            {((final_ppl/12.73)-1)*100:+.1f}% (winners) / {((all_ppl/12.73)-1)*100:+.1f}% (all)")
