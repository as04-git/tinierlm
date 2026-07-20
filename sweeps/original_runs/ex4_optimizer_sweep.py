#!/usr/bin/env python
"""
Comprehensive optimizer sweep using NVIDIA Emerging-Optimizers.
All optimizers are drop-in, with XSA + SWA + softcap + 367K data.

Tests: NVIDIA SOAP, PSGDPro, Muon, AdaptiveMuon, Scion, MOP, Lion, REKLS.
Each at 1-2 LRs. Best ones also at BS=256.
"""
import sys, os, math, random, time, json, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as torch_data
import tokenizers, datasets, huggingface_hub

from emerging_optimizers.soap import SOAP as NvSOAP
from emerging_optimizers.psgd import PSGDPro
from emerging_optimizers.orthogonalized_optimizers.muon import Muon as NvMuon
from emerging_optimizers.orthogonalized_optimizers.adaptive_muon import AdaptiveMuon
from emerging_optimizers.orthogonalized_optimizers.scion import Scion
from emerging_optimizers.orthogonalized_optimizers.mop import MOP
from emerging_optimizers.orthogonalized_optimizers.polargrad import PolarGrad
from emerging_optimizers.scalar_optimizers.lion import Lion
from emerging_optimizers.soap.rekls import REKLS

SEED = 42
REPO_ID = "ChemCogLab/tinier_stories"
TOKENIZER_FILE = "tinier_stories_bpe_512.json"
MAX_SEQ_LENGTH = 196; VOCAB_SIZE = 512; SEQ = MAX_SEQ_LENGTH - 1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOKEN_BUDGET = 30_000_000; MAX_PARAMS = 5_000_000
print(f"Device: {DEVICE}")
if DEVICE.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name()} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

tokenizer_path = huggingface_hub.hf_hub_download(repo_id=REPO_ID, filename=TOKENIZER_FILE, repo_type="dataset")
tokenizer = tokenizers.Tokenizer.from_file(tokenizer_path)
PAD_ID = tokenizer.token_to_id("[PAD]"); BOS_ID = tokenizer.token_to_id("[BOS]")
ds = datasets.load_dataset(REPO_ID)
print(f"Training set: {len(ds['train'])} stories")

save_dir = './checkpoints'
os.makedirs(save_dir, exist_ok=True)

# ===========================================================================
# Data + Model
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
    def __init__(self, d, h, use_xsa=False):
        super().__init__(); self.h=h; self.hd=d//h; self.use_xsa=use_xsa
        self.qkv=nn.Linear(d,3*d,bias=False); self.out=nn.Linear(d,d,bias=False)
    def forward(self, x):
        B,T,C=x.size()
        qkv=self.qkv(x).reshape(B,T,3,self.h,self.hd).permute(2,0,3,1,4)
        q,k,v=qkv.unbind(0)
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        if self.use_xsa:
            vn = F.normalize(v, dim=-1)
            y = y - (y * vn).sum(dim=-1, keepdim=True) * vn
        return self.out(y.transpose(1,2).contiguous().reshape(B,T,C))

class Block(nn.Module):
    def __init__(self, d, h, use_xsa=False):
        super().__init__()
        self.ln1=RMSNorm(d); self.attn=Attn(d,h,use_xsa); self.ln2=RMSNorm(d)
        self.mlp=nn.Sequential(nn.Linear(d,4*d,bias=False),nn.GELU(),nn.Linear(4*d,d,bias=False))
    def forward(self, x):
        x = x + self.attn(self.ln1(x)); x = x + self.mlp(self.ln2(x)); return x

class TinierLM(nn.Module):
    def __init__(self, vocab=512, seq=195, d=128, h=4, n=2, softcap=15.0, use_xsa=False):
        super().__init__()
        self.softcap = softcap
        self.wte=nn.Embedding(vocab,d)
        self.wpe=nn.Parameter(torch.zeros(1,seq,d)); nn.init.normal_(self.wpe,std=0.02)
        self.blocks=nn.ModuleList([Block(d,h,use_xsa) for _ in range(n)])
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
    def __init__(self, total, label="", interval=30):
        self.total=total; self.label=label; self.interval=interval
        self.t0=time.time(); self.last_print=0
    def update(self, current, extra=""):
        now=time.time()
        if now-self.last_print < self.interval and current < self.total: return
        self.last_print=now
        pct=100*current/self.total; elapsed=now-self.t0
        eta=(elapsed/max(current,1))*(self.total-current)
        print(f"  [{self.label}] {pct:.0f}% | {elapsed:.0f}s | ETA {eta:.0f}s {extra}")
        sys.stdout.flush()

# ===========================================================================
# Optimizer factory
# ===========================================================================
def _split_params(model):
    """Split model params into 2D (hidden weights) and 1D (norms, embeddings, positional)."""
    p2d = [p for n,p in model.named_parameters() if p.ndim==2 and 'wte' not in n and 'lm_head' not in n and p.requires_grad]
    p1d = [p for n,p in model.named_parameters() if not(p.ndim==2 and 'wte' not in n and 'lm_head' not in n) and p.requires_grad]
    return p2d, p1d

def make_optimizer(name, model, lr, wd=0.1):
    """
    Create optimizer with correct scaling and kwargs per optimizer's convention.

    Scale conventions (from source code analysis):
      torch.optim.Muon:  shape_scaling max(1,m/n)^0.5     → lr ~0.03
      NV Muon spectral:  max(m,n)^0.5 ≈ 15-30x larger     → lr ~0.001
      NV Muon shape:     same as torch Muon                 → lr ~0.03
      AdaptiveMuon:      spectral + moment2 div             → lr ~0.001-0.003
      Scion:             unit_rms_norm (m/n)^0.5            → lr ~0.03-0.1
      MOP:               nuclear_norm O(min(m,n))           → lr ~1e-4 to 1e-3
      PolarGrad:         <orth_grad, grad> ≈ nuclear_norm   → lr ~1e-4 to 1e-3
      NV SOAP:           Adam-style (no geom scaling)       → lr ~3e-4 to 1e-3
      REKLS:             same as SOAP                       → lr ~3e-4 to 1e-3
      PSGDPro:           whitening precond                  → lr ~1e-3 to 3e-3
      Lion:              sign-based                         → lr ~1e-4
    """
    params = [p for p in model.parameters() if p.requires_grad]
    p2d, p1d = _split_params(model)
    adamw_1d_lr = 8e-4  # fixed proven 1D LR

    def _with_adamw_1d(opt_2d):
        opt_1d = torch.optim.AdamW(p1d, lr=adamw_1d_lr, betas=(0.9,0.95), weight_decay=wd)
        return (opt_2d, opt_1d)

    # --- Muon family (2D only, shape_scaling to match torch Muon LR range) ---
    if name == 'nv_muon':
        return _with_adamw_1d(
            NvMuon(p2d, lr=lr, weight_decay=wd, momentum=0.95,
                   fp32_matmul_prec='medium', scale_mode='shape_scaling'))

    elif name == 'adaptive_muon':
        # spectral (default) + moment2 normalization (adamuon).
        # moment2 needs ~20 steps to warm up (beta2=0.95).
        # Use default spectral scaling with AdamW-scale lr.
        return _with_adamw_1d(
            AdaptiveMuon(p2d, lr=lr, weight_decay=wd, momentum=0.95,
                         nesterov=False, fp32_matmul_prec='medium'))
        # lr should be ~0.001-0.003 when called

    elif name == 'scion':
        # unit_rms_norm (m/n)^0.5. No weight_decay param — Frank-Wolfe constraint.
        return _with_adamw_1d(
            Scion(p2d, lr=lr, momentum=0.95, fp32_matmul_prec='medium'))

    elif name == 'mop':
        # nuclear_norm default: scale = sum(SVD(momentum)) ≈ O(min(m,n))
        # For d=224 layers: ~224x scaling. Needs very small lr.
        return _with_adamw_1d(
            MOP(p2d, lr=lr, weight_decay=wd, momentum=0.95,
                fp32_matmul_prec='medium'))
        # lr should be ~1e-4 to 1e-3 when called

    elif name == 'polargrad':
        # scale = <orth_grad, grad>, similar magnitude to nuclear_norm
        return _with_adamw_1d(
            PolarGrad(p2d, lr=lr, weight_decay=wd, momentum=0.95,
                      fp32_matmul_prec='medium'))
        # lr should be ~1e-4 to 1e-3 when called

    # --- Preconditioned (2D only, Adam-scale LRs) ---
    elif name == 'nv_soap':
        return _with_adamw_1d(
            NvSOAP(p2d, lr=lr, weight_decay=wd, betas=(0.9, 0.95),
                   shampoo_beta=0.95, precondition_frequency=10))

    elif name == 'rekls':
        return _with_adamw_1d(
            REKLS(p2d, lr=lr, weight_decay=wd, betas=(0.9, 0.95)))

    # --- PSGDPro (all shapes, whitening precond) ---
    elif name == 'psgd':
        return PSGDPro(params, lr=lr, weight_decay=wd, momentum=0.9,
                       precond_lr=0.1, warmup_steps=500)

    # --- Scalar ---
    elif name == 'lion':
        return Lion(params, lr=lr, weight_decay=wd, betas=(0.9, 0.99))

    # --- Baseline ---
    elif name == 'torch_muon':
        opt_m = torch.optim.Muon(p2d, lr=lr, momentum=0.95, weight_decay=wd)
        opt_a = torch.optim.AdamW(p1d, lr=adamw_1d_lr, betas=(0.9,0.95), weight_decay=wd)
        return (opt_m, opt_a)
    else:
        raise ValueError(f"Unknown optimizer: {name}")

# ===========================================================================
# Training
# ===========================================================================
def train_run(model, dataset, budget, opt_name, lr, batch_size=128,
              swa_start_frac=0.9, swa_cycle_steps=25, label=""):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    model = model.to(DEVICE)
    tl, vl, tstl = create_loaders(dataset, batch_size=batch_size)

    opt = make_optimizer(opt_name, model, lr)
    dual_opt = isinstance(opt, tuple)
    if dual_opt:
        opt_m, opt_a = opt
        init_lrs = []
        for pg in opt_m.param_groups:
            init_lrs.append((pg['lr'], pg))
        for pg in opt_a.param_groups:
            init_lrs.append((pg['lr'], pg))
    else:
        init_lrs = [(pg['lr'], pg) for pg in opt.param_groups]

    total_steps = budget//(batch_size*SEQ)+1; warmup=min(100,total_steps//10)
    eval_interval = max(1, total_steps // 10)
    swa_step_start = int(swa_start_frac * total_steps)

    swa_model = None; swa_count = 0
    log = {'label': label, 'val_ppl': [], 'optimizer': opt_name, 'lr': lr, 'batch_size': batch_size}
    progress = ProgressTracker(budget, label)

    model.train(); seen=0; step=0; t0=time.time()

    while seen < budget:
        for x,y in tl:
            if seen >= budget: break
            x,y=x.to(DEVICE),y.to(DEVICE)

            loss=F.cross_entropy(model(x).reshape(-1,VOCAB_SIZE),y.reshape(-1),ignore_index=PAD_ID)

            if dual_opt:
                opt_m.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                opt_m.step(); opt_a.step()
            else:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                opt.step()

            loss_val = loss.item()

            # Cosine LR
            if step < warmup:
                lr_mult = (step+1)/warmup
            else:
                prog = (step-warmup)/max(1, total_steps-warmup)
                lr_mult = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
            for il,pg in init_lrs: pg['lr']=il*lr_mult

            # SWA
            if step >= swa_step_start:
                if swa_model is None:
                    swa_model = copy.deepcopy(model); swa_count = 1
                elif (step - swa_step_start) % swa_cycle_steps == 0:
                    swa_count += 1
                    a = 1.0 / swa_count
                    for sp, mp in zip(swa_model.parameters(), model.parameters()):
                        sp.data.mul_(1-a).add_(mp.data, alpha=a)

            step+=1; seen+=x.numel()
            progress.update(seen, f"loss={loss_val:.3f}")

            # Early abort: if loss is still >10 after 50 steps, LR is wrong
            if step == 50 and loss_val > 10:
                print(f"  [{label}] ABORT: loss={loss_val:.1f} after 50 steps (likely bad LR)")
                log['final_test_ppl'] = 999.0
                log['aborted'] = True
                log['abort_loss'] = loss_val
                return log

            if step % eval_interval == 0:
                vppl = calculate_perplexity(model, vl)
                log['val_ppl'].append({'step': step, 'tokens': seen, 'ppl': round(vppl, 4)})
                print(f"  [{label}] EVAL step={step} val_ppl={vppl:.3f} ({time.time()-t0:.0f}s)")
                sys.stdout.flush()
                model.train()

    tppl = calculate_perplexity(model, tstl)
    vppl = calculate_perplexity(model, vl)
    log['final_test_ppl'] = round(tppl,4)
    log['final_val_ppl'] = round(vppl,4)
    print(f"  [{label}] Final: test={tppl:.3f} val={vppl:.3f}")
    torch.save(model.state_dict(), os.path.join(save_dir, f'{label}_final.pt'))

    if swa_model:
        st = calculate_perplexity(swa_model, tstl)
        sv = calculate_perplexity(swa_model, vl)
        log['swa_test_ppl'], log['swa_val_ppl'] = round(st,4), round(sv,4)
        print(f"  [{label}] SWA: test={st:.3f} val={sv:.3f} ({swa_count} ckpts)")
        torch.save(swa_model.state_dict(), os.path.join(save_dir, f'{label}_swa.pt'))

    sys.stdout.flush()
    return log

# ===========================================================================
# SWEEP CONFIG
# ===========================================================================
# Each entry: (optimizer_name, lr, batch_size)
# LRs chosen based on: Muon-family ~0.02-0.04, SOAP-family ~0.01-0.03,
# PSGD ~0.003-0.01, Lion ~1e-4 (sign-based, needs tiny LR)
SWEEP = [
    # Baseline (already known: SWA PPL 3.203)
    ('torch_muon', 0.03, 128),

    # --- Muon family (shape_scaling, lr ~0.03) ---
    ('nv_muon',       0.03,  128),
    ('scion',         0.03,  128),  # unit_rms_norm, conservative
    ('scion',         0.1,   128),  # try higher since scaling is smaller

    # --- AdaptiveMuon (spectral + moment2, lr ~0.001-0.003) ---
    ('adaptive_muon', 0.001, 128),
    ('adaptive_muon', 0.003, 128),

    # --- MOP / PolarGrad (nuclear_norm, lr ~1e-4 to 1e-3) ---
    ('mop',           3e-4,  128),
    ('mop',           1e-3,  128),
    ('polargrad',     3e-4,  128),
    ('polargrad',     1e-3,  128),

    # --- SOAP/REKLS (Adam-scale, lr ~3e-4 to 1e-3) ---
    ('nv_soap',  3e-4,  128),
    ('nv_soap',  1e-3,  128),
    ('rekls',    3e-4,  128),
    ('rekls',    1e-3,  128),

    # --- PSGDPro (lr ~1e-3 to 3e-3, warmup=500) ---
    ('psgd',     1e-3,  128),
    ('psgd',     3e-3,  128),

    # --- Lion (sign-based, lr ~1e-4) ---
    ('lion',     1e-4,  128),
]

# ===========================================================================
# RUN
# ===========================================================================
all_logs = {}
print(f"\nRunning {len(SWEEP)} optimizer configs, all with XSA + SWA + softcap + 367K\n")

for opt_name, lr, bs in SWEEP:
    tag = f"{opt_name}_lr{lr}_bs{bs}"
    print(f"{'='*60}\n  {tag}\n{'='*60}")
    m = TinierLM(VOCAB_SIZE, SEQ, 224, 4, 8, softcap=15, use_xsa=True)
    try:
        all_logs[tag] = train_run(m, ds, TOKEN_BUDGET, opt_name, lr, batch_size=bs, label=tag)
    except Exception as e:
        print(f"  [{tag}] FAILED: {e}")
        all_logs[tag] = {'label': tag, 'error': str(e), 'final_test_ppl': 999.0}
    # Free GPU memory between runs
    del m
    torch.cuda.empty_cache()

# ===========================================================================
# SUMMARY
# ===========================================================================
print("\n" + "="*60)
print("  OPTIMIZER SWEEP RESULTS (all with XSA)")
print("="*60)
print(f"  {'Config':<35} {'Test PPL':>10} {'SWA PPL':>10}")
print(f"  {'-'*35} {'-'*10} {'-'*10}")
for name, log in sorted(all_logs.items(), key=lambda x: min(x[1].get('final_test_ppl', 999), x[1].get('swa_test_ppl', 999))):
    if 'error' in log:
        print(f"  {name:<35} {'FAILED':>10} {log['error'][:20]:>10}")
    else:
        swa = log.get('swa_test_ppl', '-')
        if isinstance(swa, float): swa = f"{swa:.3f}"
        print(f"  {name:<35} {log['final_test_ppl']:>10.3f} {swa:>10}")

with open('./optimizer_sweep_logs.json', 'w') as f:
    json.dump(all_logs, f, indent=2)
print(f"\nLogs saved to optimizer_sweep_logs.json")
print(f"Checkpoints in {save_dir}/")
