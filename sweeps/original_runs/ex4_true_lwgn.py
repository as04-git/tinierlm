#!/usr/bin/env python
"""
True Layerwise Gauss-Newton using torch.func linearization.

Following Abreu et al. (2025) Section 6.3 exactly:
  For each layer l:
    1. Linearize model w.r.t. θ_l: f_lin(θ_l) = f(θ₀) + J_l·(θ_l - θ_l₀)
    2. Compute loss on linearized output
    3. Inner Muon steps to minimize this convexified loss
  Merge all layer updates, line search, apply.

Uses torch.func.jvp for the linearization (equivalent to neural-tangents JVP).
This is the mathematically correct GN — the quadratic minimized by inner Muon
has the layerwise GN matrix as its Hessian (Appendix A of the paper).
"""
import sys, os, math, random, time, json, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as torch_data
import tokenizers, datasets, huggingface_hub
from torch.func import functional_call, jvp, grad

SEED = 42
REPO_ID = "ChemCogLab/tinier_stories"
TOKENIZER_FILE = "tinier_stories_bpe_512.json"
MAX_SEQ_LENGTH = 196; VOCAB_SIZE = 512; SEQ = MAX_SEQ_LENGTH - 1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOKEN_BUDGET = 30_000_000; MAX_PARAMS = 5_000_000

tokenizer_path = huggingface_hub.hf_hub_download(repo_id=REPO_ID, filename=TOKENIZER_FILE, repo_type="dataset")
tokenizer = tokenizers.Tokenizer.from_file(tokenizer_path)
PAD_ID = tokenizer.token_to_id("[PAD]"); BOS_ID = tokenizer.token_to_id("[BOS]")
ds = datasets.load_dataset(REPO_ID)

save_dir = '/home/as04/3S/ece324/assessment2/checkpoints'
os.makedirs(save_dir, exist_ok=True)

# ===========================================================================
# Model & data (identical to other experiments)
# ===========================================================================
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

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__(); self.eps=eps; self.weight=nn.Parameter(torch.ones(d))
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+self.eps) * self.weight

class Attn(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.h=h; self.hd=d//h
        self.qkv=nn.Linear(d,3*d,bias=False); self.out=nn.Linear(d,d,bias=False)
        self.scale = self.hd ** -0.5
    def forward(self, x):
        B,T,C=x.size()
        qkv=self.qkv(x).reshape(B,T,3,self.h,self.hd).permute(2,0,3,1,4)
        q,k,v=qkv.unbind(0)
        # Manual attention (F.scaled_dot_product_attention doesn't support forward-mode AD)
        attn = (q @ k.transpose(-2,-1)) * self.scale
        # Causal mask
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        attn = attn.masked_fill(mask, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        y = attn @ v
        return self.out(y.transpose(1,2).contiguous().reshape(B,T,C))

class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1=RMSNorm(d); self.attn=Attn(d,h); self.ln2=RMSNorm(d)
        self.mlp=nn.Sequential(nn.Linear(d,4*d,bias=False),nn.GELU(),nn.Linear(4*d,d,bias=False))
    def forward(self, x):
        x = x + self.attn(self.ln1(x)); x = x + self.mlp(self.ln2(x)); return x

class TinierLM(nn.Module):
    def __init__(self, vocab=512, seq=195, d=128, h=4, n=2, softcap=15.0):
        super().__init__()
        self.softcap = softcap
        self.wte=nn.Embedding(vocab,d)
        self.wpe=nn.Parameter(torch.zeros(1,seq,d)); nn.init.normal_(self.wpe,std=0.02)
        self.blocks=nn.ModuleList([Block(d,h) for _ in range(n)])
        self.ln_f=RMSNorm(d); self.lm_head=nn.Linear(d,vocab,bias=False)
        self.lm_head.weight=self.wte.weight
    def forward(self, idx):
        B,T=idx.size(); x=self.wte(idx)+self.wpe[:,:T,:]
        for b in self.blocks: x=b(x)
        logits = self.lm_head(self.ln_f(x))
        if self.softcap > 0:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits

def count_params(m):
    return sum(p.numel() for p in set(m.parameters()) if p.requires_grad)

def calculate_perplexity(model, loader):
    model.eval(); losses=[]
    with torch.inference_mode():
        for x,y in loader:
            x,y=x.to(DEVICE),y.to(DEVICE)
            l=F.cross_entropy(model(x).reshape(-1,VOCAB_SIZE),y.reshape(-1),ignore_index=PAD_ID)
            losses.append(l.item())
    return math.exp(sum(losses)/len(losses))

class ProgressTracker:
    def __init__(self, total, label="", interval=15):
        self.total=total; self.label=label; self.interval=interval
        self.t0=time.time(); self.last_print=0
    def update(self, current, extra=""):
        now=time.time()
        if now-self.last_print < self.interval and current < self.total: return
        self.last_print=now
        pct=100*current/self.total; elapsed=now-self.t0
        eta=(elapsed/max(current,1))*(self.total-current)
        print(f"  [{self.label}] {pct:.0f}% | {elapsed:.0f}s elapsed | ETA {eta:.0f}s {extra}")
        sys.stdout.flush()

# ===========================================================================
# Newton-Schulz orthogonalization (Muon's core operation)
# ===========================================================================
def newton_schulz_ortho(M, iters=3):
    """Orthogonalize M via Newton-Schulz iteration (same as torch.optim.Muon)."""
    X = M / (M.norm() + 1e-7)
    for _ in range(iters):
        A = X @ X.T
        X = 1.5 * X - 0.5 * A @ X
    return X

# ===========================================================================
# True Layerwise GN step
# ===========================================================================
def layerwise_gn_step(model, x, y, gn_layer_names, inner_steps=5, inner_lr=0.01,
                       line_search_steps=5, wd_delta=0.01):
    """
    One outer layerwise GN step following Abreu et al. Section 6.3.

    For each 2D layer:
      1. Linearize model output w.r.t. that layer using torch.func.jvp
      2. Compute cross-entropy loss on linearized output
      3. Inner Muon steps on the delta to minimize linearized loss
    Merge deltas, line search, apply.
    """
    model.eval()  # we handle gradients manually

    # Get named parameters dict for functional_call
    params_dict = dict(model.named_parameters())
    orig_data = {name: p.data.clone() for name, p in params_dict.items()}

    # Compute f(θ₀, x) once — the base model output at current params
    with torch.no_grad():
        f_theta0 = model(x)  # (B, T, V)

    layer_deltas = {}

    for layer_name in gn_layer_names:
        param = params_dict[layer_name]
        # delta: the perturbation we're optimizing
        delta = torch.zeros_like(param, requires_grad=True)

        # Inner Muon momentum
        momentum = torch.zeros_like(param)
        mu = 0.95

        for inner_step in range(inner_steps):
            # Compute linearized output: f_lin = f(θ₀) + J_l · δ
            # where J_l · δ is the JVP of f w.r.t. layer_name's param in direction δ
            #
            # We use torch.func.jvp with functional_call:
            # Define a function that maps param_value -> model output

            def model_fn(param_val):
                # Create a params dict with this layer's param replaced
                new_params = {n: p for n, p in params_dict.items()}
                new_params[layer_name] = param_val
                return functional_call(model, new_params, (x,))

            # JVP: (f(θ₀), J·δ) where J is Jacobian of f w.r.t. this layer's param
            # We need the tangent at the current param value in direction delta
            _, jvp_out = jvp(model_fn, (param.data,), (delta,))
            # jvp_out has shape (B, T, V) — the directional derivative

            # Linearized output: f_lin = f(θ₀) + J·δ
            f_lin = f_theta0.detach() + jvp_out  # (B, T, V)

            # Loss on linearized output
            loss_lin = F.cross_entropy(f_lin.reshape(-1, VOCAB_SIZE),
                                        y.reshape(-1), ignore_index=PAD_ID)

            # L2 regularization on delta magnitude (paper's "loss weight decay")
            loss_lin = loss_lin + wd_delta * delta.pow(2).sum()

            # Gradient of linearized loss w.r.t. delta
            grad_delta = torch.autograd.grad(loss_lin, delta, retain_graph=False)[0]

            # Muon-like update: NS orthogonalization of momentum
            momentum.mul_(mu).add_(grad_delta)

            if momentum.ndim == 2:
                update = newton_schulz_ortho(momentum)
            else:
                update = momentum / (momentum.norm() + 1e-7)

            # Inner LR with cosine decay within inner loop
            inner_progress = inner_step / max(1, inner_steps - 1)
            inner_lr_t = inner_lr * (0.5 + 0.5 * math.cos(math.pi * inner_progress))
            delta = (delta.data - inner_lr_t * update).requires_grad_(True)

        layer_deltas[layer_name] = delta.data

    # Line search over merged update
    # Try step sizes 2^(-i/2) for i in 0..N  (matching paper's Appendix C)
    best_alpha = 0.0
    best_loss = float('inf')

    with torch.no_grad():
        for i in range(line_search_steps):
            alpha = 2.0 ** (-i / 2.0)
            # Apply all deltas scaled by alpha
            for name, p in params_dict.items():
                if name in layer_deltas:
                    p.data = orig_data[name] + alpha * layer_deltas[name]
            logits_ls = model(x)
            loss_ls = F.cross_entropy(logits_ls.reshape(-1, VOCAB_SIZE),
                                       y.reshape(-1), ignore_index=PAD_ID).item()
            if loss_ls < best_loss:
                best_loss = loss_ls
                best_alpha = alpha

        # Apply best alpha
        for name, p in params_dict.items():
            if name in layer_deltas:
                p.data = orig_data[name] + best_alpha * layer_deltas[name]
            else:
                p.data = orig_data[name]

    return best_loss, best_alpha


# ===========================================================================
# Training loop
# ===========================================================================
def train_lwgn(model, dataset, budget, inner_steps=5, inner_lr=0.01,
               adamw_lr=8e-4, swa_start_frac=0.9, swa_cycle_steps=25,
               label=""):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    model = model.to(DEVICE)
    tl, vl, tstl = create_loaders(dataset, batch_size=128)

    # Identify 2D layers for GN, 1D for AdamW
    gn_layer_names = [n for n, p in model.named_parameters()
                       if p.ndim == 2 and 'wte' not in n and 'lm_head' not in n and p.requires_grad]
    adamw_params = [p for n, p in model.named_parameters()
                     if not (p.ndim == 2 and 'wte' not in n and 'lm_head' not in n) and p.requires_grad]

    print(f"  GN layers: {len(gn_layer_names)}, AdamW params: {len(adamw_params)}")
    print(f"  GN layer names: {gn_layer_names[:3]}...")

    opt_adamw = torch.optim.AdamW(adamw_params, lr=adamw_lr, betas=(0.9, 0.95), weight_decay=0.1)
    init_adamw_lr = adamw_lr

    total_steps = budget // (128 * SEQ) + 1
    warmup = min(100, total_steps // 10)
    eval_interval = max(1, total_steps // 10)
    swa_step_start = int(swa_start_frac * total_steps) if swa_start_frac else None

    swa_model = None; swa_count = 0
    log = {'label': label, 'val_ppl': []}
    progress = ProgressTracker(budget, label)

    seen = 0; step = 0; t0 = time.time()

    while seen < budget:
        for x, y in tl:
            if seen >= budget: break
            x, y = x.to(DEVICE), y.to(DEVICE)

            # Cosine LR schedule for inner_lr and adamw_lr
            if step < warmup:
                lr_mult = (step + 1) / warmup
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                lr_mult = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))

            # GN step for 2D params
            loss_val, alpha = layerwise_gn_step(
                model, x, y, gn_layer_names,
                inner_steps=inner_steps,
                inner_lr=inner_lr * lr_mult,
                line_search_steps=5,
                wd_delta=0.01
            )

            # AdamW step for 1D params (compute fresh gradient)
            model.train()
            logits = model(x)
            loss_1d = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1), ignore_index=PAD_ID)
            opt_adamw.zero_grad(set_to_none=True)
            # Only backward for adamw params
            loss_1d.backward()
            torch.nn.utils.clip_grad_norm_(adamw_params, 1.0)
            for pg in opt_adamw.param_groups:
                pg['lr'] = init_adamw_lr * lr_mult
            opt_adamw.step()

            # SWA
            if swa_step_start and step >= swa_step_start:
                if swa_model is None:
                    swa_model = copy.deepcopy(model); swa_count = 1
                elif swa_cycle_steps and (step - swa_step_start) % swa_cycle_steps == 0:
                    swa_count += 1
                    a = 1.0 / swa_count
                    for sp, mp in zip(swa_model.parameters(), model.parameters()):
                        sp.data.mul_(1 - a).add_(mp.data, alpha=a)

            step += 1; seen += x.numel()
            progress.update(seen, f"loss={loss_val:.3f} α={alpha:.3f}")

            if step % eval_interval == 0:
                vppl = calculate_perplexity(model, vl)
                log['val_ppl'].append({'step': step, 'tokens': seen, 'ppl': round(vppl, 4)})
                print(f"  [{label}] EVAL step={step} val_ppl={vppl:.3f} ({time.time()-t0:.0f}s)")
                sys.stdout.flush()
                model.train()

    # Final evals
    tppl = calculate_perplexity(model, tstl)
    vppl = calculate_perplexity(model, vl)
    log['final_test_ppl'] = round(tppl, 4)
    log['final_val_ppl'] = round(vppl, 4)
    print(f"  [{label}] Final: test_ppl={tppl:.3f} val_ppl={vppl:.3f}")
    torch.save(model.state_dict(), os.path.join(save_dir, f'{label}_final.pt'))

    if swa_model is not None:
        swa_tppl = calculate_perplexity(swa_model, tstl)
        swa_vppl = calculate_perplexity(swa_model, vl)
        log['swa_test_ppl'] = round(swa_tppl, 4)
        log['swa_val_ppl'] = round(swa_vppl, 4)
        print(f"  [{label}] SWA: test_ppl={swa_tppl:.3f} val_ppl={swa_vppl:.3f} ({swa_count} ckpts)")
        torch.save(swa_model.state_dict(), os.path.join(save_dir, f'{label}_swa.pt'))

    sys.stdout.flush()
    return log


# ===========================================================================
# EXPERIMENTS
# ===========================================================================
all_logs = {}

# EXP 1: True LWGN, 5 inner steps
print("="*60 + "\n  True Layerwise GN (5 inner steps, lr=0.01)\n" + "="*60)
m = TinierLM(VOCAB_SIZE, SEQ, 224, 4, 8, softcap=15)
print(f"  Params: {count_params(m):,}")
log1 = train_lwgn(m, ds, TOKEN_BUDGET, inner_steps=5, inner_lr=0.01,
                   swa_start_frac=0.9, swa_cycle_steps=25,
                   label="true_lwgn_s5_lr01")
all_logs['true_lwgn_5'] = log1

# EXP 2: True LWGN, 10 inner steps, lower lr
print("\n" + "="*60 + "\n  True Layerwise GN (10 inner steps, lr=0.005)\n" + "="*60)
m = TinierLM(VOCAB_SIZE, SEQ, 224, 4, 8, softcap=15)
log2 = train_lwgn(m, ds, TOKEN_BUDGET, inner_steps=10, inner_lr=0.005,
                   swa_start_frac=0.9, swa_cycle_steps=25,
                   label="true_lwgn_s10_lr005")
all_logs['true_lwgn_10'] = log2

# EXP 3: True LWGN, 3 inner steps (cheaper, more outer steps per token)
print("\n" + "="*60 + "\n  True Layerwise GN (3 inner steps, lr=0.015)\n" + "="*60)
m = TinierLM(VOCAB_SIZE, SEQ, 224, 4, 8, softcap=15)
log3 = train_lwgn(m, ds, TOKEN_BUDGET, inner_steps=3, inner_lr=0.015,
                   swa_start_frac=0.9, swa_cycle_steps=25,
                   label="true_lwgn_s3_lr015")
all_logs['true_lwgn_3'] = log3

# Summary
print("\n" + "="*60)
print("  TRUE LAYERWISE GN RESULTS")
print("="*60)
for name, log in sorted(all_logs.items(), key=lambda x: min(x[1]['final_test_ppl'], x[1].get('swa_test_ppl', float('inf')))):
    swa = log.get('swa_test_ppl', '-')
    if isinstance(swa, float): swa = f"{swa:.3f}"
    print(f"  {name:<25} final={log['final_test_ppl']:.3f}  SWA={swa}")

with open('/home/as04/3S/ece324/assessment2/true_lwgn_logs.json', 'w') as f:
    json.dump(all_logs, f, indent=2)
print(f"\nLogs saved to true_lwgn_logs.json")
