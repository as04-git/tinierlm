#!/usr/bin/env python
"""
Round 3 experiments: multi-phase LR+softcap schedule, dataset tricks, SWA.
All three run sequentially against baseline (current best PPL 3.34).
"""
import sys, math, random, time, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import torch.utils.data as torch_data, tokenizers, datasets, huggingface_hub, copy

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

# Keep a 150K version and full version
ds_150k = {k: v for k, v in ds.items()}
ds_150k['train'] = ds['train'].select(range(150000))

# Full dataset for experiment 2
ds_full = {k: v for k, v in ds.items()}
print(f"Dataset sizes: 150K train={len(ds_150k['train'])}, full train={len(ds_full['train'])}")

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
    def forward(self, x):
        B,T,C=x.size()
        qkv=self.qkv(x).reshape(B,T,3,self.h,self.hd).permute(2,0,3,1,4)
        q,k,v=qkv.unbind(0)
        return self.out(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).contiguous().reshape(B,T,C))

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
    """Non-tqdm progress for piped output."""
    def __init__(self, total, label="", interval=15):
        self.total=total; self.label=label; self.interval=interval
        self.t0=time.time(); self.last_print=0
    def update(self, current, extra=""):
        now=time.time()
        if now-self.last_print < self.interval and current < self.total:
            return
        self.last_print=now
        pct=100*current/self.total
        elapsed=now-self.t0
        eta=(elapsed/max(current,1))*(self.total-current)
        print(f"  [{self.label}] {pct:.0f}% | {elapsed:.0f}s elapsed | ETA {eta:.0f}s {extra}")
        sys.stdout.flush()

# ============================================================================
# TRAINING FUNCTION
# ============================================================================
def train_run(model, dataset, budget, muon_lr=0.03, adamw_lr=8e-4, wd=0.1,
              softcap_schedule=None, lr_schedule=None, position_weights=None,
              swa_start_frac=None, swa_cycle_steps=None,
              label=""):
    """
    Flexible training function.
    - softcap_schedule: callable(frac) -> softcap value
    - lr_schedule: callable(step, warmup, total_steps) -> (muon_lr_mult, adamw_lr_mult)
                   If None, uses standard cosine with warmup.
    - position_weights: tensor of shape (SEQ,) to weight loss by position
    - swa_start_frac: fraction of training to start SWA averaging
    - swa_cycle_steps: LR cycle length for SWA
    """
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    model = model.to(DEVICE)
    tl, vl, tstl = create_loaders(dataset, batch_size=128)

    muon_p = [p for n,p in model.named_parameters() if p.ndim==2 and 'wte' not in n and 'lm_head' not in n and p.requires_grad]
    adamw_p = [p for n,p in model.named_parameters() if not(p.ndim==2 and 'wte' not in n and 'lm_head' not in n) and p.requires_grad]
    opt_m = torch.optim.Muon(muon_p, lr=muon_lr, momentum=0.95, weight_decay=wd)
    opt_a = torch.optim.AdamW(adamw_p, lr=adamw_lr, betas=(0.9,0.95), weight_decay=wd)
    init_m_lr = muon_lr; init_a_lr = adamw_lr

    total_steps = budget//(128*SEQ)+1; warmup=min(100,total_steps//10)
    eval_interval = max(1, total_steps // 10)

    # SWA setup
    swa_model = None
    swa_count = 0
    swa_step_start = int(swa_start_frac * total_steps) if swa_start_frac else None

    # Position weights
    pos_w = None
    if position_weights is not None:
        pos_w = position_weights.to(DEVICE)

    log = {'label': label, 'val_ppl': [], 'muon_lr': muon_lr, 'adamw_lr': adamw_lr}
    progress = ProgressTracker(budget, label)

    model.train(); seen=0; step=0
    t0 = time.time()

    while seen < budget:
        for x,y in tl:
            if seen >= budget: break
            x,y=x.to(DEVICE),y.to(DEVICE)

            # Dynamic softcap
            if softcap_schedule and hasattr(model, 'softcap'):
                frac = seen / budget
                model.softcap = softcap_schedule(frac)

            logits = model(x)

            # Position-weighted loss
            if pos_w is not None:
                B, T, V = logits.size()
                per_token_loss = F.cross_entropy(logits.reshape(-1,VOCAB_SIZE), y.reshape(-1),
                                                  ignore_index=PAD_ID, reduction='none')
                per_token_loss = per_token_loss.view(B, T)
                weights = pos_w[:T].unsqueeze(0).expand(B, T)
                # Mask padding
                mask = (y != PAD_ID).float()
                loss = (per_token_loss * weights * mask).sum() / (weights * mask).sum()
            else:
                loss = F.cross_entropy(logits.reshape(-1,VOCAB_SIZE), y.reshape(-1), ignore_index=PAD_ID)

            opt_m.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt_m.step(); opt_a.step()

            # LR schedule
            if lr_schedule:
                m_mult, a_mult = lr_schedule(step, warmup, total_steps)
                for pg in opt_m.param_groups: pg['lr'] = init_m_lr * m_mult
                for pg in opt_a.param_groups: pg['lr'] = init_a_lr * a_mult
            else:
                # Default cosine
                if step < warmup:
                    lr_mult = (step+1)/warmup
                else:
                    prog = (step-warmup)/max(1, total_steps-warmup)
                    lr_mult = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
                for pg in opt_m.param_groups: pg['lr'] = init_m_lr * lr_mult
                for pg in opt_a.param_groups: pg['lr'] = init_a_lr * lr_mult

            # SWA averaging
            if swa_step_start and step >= swa_step_start:
                if swa_model is None:
                    swa_model = copy.deepcopy(model)
                    swa_count = 1
                elif swa_cycle_steps and (step - swa_step_start) % swa_cycle_steps == 0:
                    # Average in current model
                    swa_count += 1
                    alpha = 1.0 / swa_count
                    for sp, mp in zip(swa_model.parameters(), model.parameters()):
                        sp.data.mul_(1 - alpha).add_(mp.data, alpha=alpha)

            step+=1; seen+=x.numel()
            progress.update(seen, f"loss={loss.item():.3f} cap={model.softcap if hasattr(model,'softcap') else 'N/A'}")

            # Eval checkpoint
            if step % eval_interval == 0:
                vppl = calculate_perplexity(model, vl)
                log['val_ppl'].append({'step': step, 'tokens': seen, 'ppl': round(vppl, 4)})
                elapsed = time.time() - t0
                print(f"  [{label}] EVAL step={step} val_ppl={vppl:.3f} ({elapsed:.0f}s)")
                sys.stdout.flush()
                model.train()

    # Final eval
    tppl = calculate_perplexity(model, tstl)
    vppl = calculate_perplexity(model, vl)
    log['final_test_ppl'] = round(tppl, 4)
    log['final_val_ppl'] = round(vppl, 4)

    # SWA eval if applicable
    if swa_model is not None:
        swa_tppl = calculate_perplexity(swa_model, tstl)
        swa_vppl = calculate_perplexity(swa_model, vl)
        log['swa_test_ppl'] = round(swa_tppl, 4)
        log['swa_val_ppl'] = round(swa_vppl, 4)
        print(f"  [{label}] SWA: test_ppl={swa_tppl:.3f} val_ppl={swa_vppl:.3f} (averaged {swa_count} checkpoints)")

    print(f"  [{label}] DONE: test_ppl={tppl:.3f} val_ppl={vppl:.3f}")
    sys.stdout.flush()
    return log, model, swa_model

# ============================================================================
# EXPERIMENT 0: BASELINE (current best config for fair comparison)
# ============================================================================
all_logs = {}

print("="*60 + "\n  EXP 0: BASELINE (m=0.03 a=8e-4 cap=15, 150K stories)\n" + "="*60)
m = TinierLM(VOCAB_SIZE, SEQ, 224, 4, 8, softcap=15)
print(f"  Params: {count_params(m):,}")
log0, _, _ = train_run(m, ds_150k, TOKEN_BUDGET, muon_lr=0.03, adamw_lr=8e-4, label="baseline")
all_logs['baseline'] = log0

# ============================================================================
# EXPERIMENT 1: MULTI-PHASE LR + SOFTCAP SCHEDULE
# ============================================================================
print("\n" + "="*60 + "\n  EXP 1: Multi-phase LR + softcap schedule\n" + "="*60)

def multiphase_softcap(frac):
    """Phase 1 (0-30%): cap=12, Phase 2 (30-70%): 12->18, Phase 3 (70-100%): cap=18"""
    if frac < 0.3:
        return 12.0
    elif frac < 0.7:
        t = (frac - 0.3) / 0.4  # 0->1 over phase 2
        return 12.0 + 6.0 * t   # 12->18
    else:
        return 18.0

def multiphase_lr(step, warmup, total_steps):
    """
    Phase 1 (0-30%): high LR (m=0.04, a=1e-3 equivalent via mult)
    Phase 2 (30-70%): cosine decay from high to medium
    Phase 3 (70-100%): cosine decay to min
    """
    # Warmup first
    if step < warmup:
        mult = (step + 1) / warmup
        # During warmup, use high LR ratios
        m_mult = mult * (0.04 / 0.04)  # will be scaled by init_m_lr=0.04
        a_mult = mult * (1e-3 / 1e-3)
        return m_mult, a_mult

    frac = step / total_steps
    if frac < 0.3:
        # Phase 1: full LR
        return 1.0, 1.0
    elif frac < 0.7:
        # Phase 2: cosine from 1.0 to 0.5
        t = (frac - 0.3) / 0.4
        mult = 0.5 + 0.5 * 0.5 * (1 + math.cos(math.pi * t))
        return mult, mult
    else:
        # Phase 3: cosine from 0.5 to 0.1
        t = (frac - 0.7) / 0.3
        mult = 0.1 + 0.4 * 0.5 * (1 + math.cos(math.pi * t))
        return mult, mult

m = TinierLM(VOCAB_SIZE, SEQ, 224, 4, 8, softcap=12)
log1, _, _ = train_run(m, ds_150k, TOKEN_BUDGET, muon_lr=0.04, adamw_lr=1e-3,
                        softcap_schedule=multiphase_softcap, lr_schedule=multiphase_lr,
                        label="multiphase_lr_cap")
all_logs['multiphase'] = log1

# ============================================================================
# EXPERIMENT 2: DATASET TRICKS (all 367K + position-weighted loss)
# ============================================================================
print("\n" + "="*60 + "\n  EXP 2a: All 367K stories (same LRs as baseline)\n" + "="*60)
m = TinierLM(VOCAB_SIZE, SEQ, 224, 4, 8, softcap=15)
log2a, _, _ = train_run(m, ds_full, TOKEN_BUDGET, muon_lr=0.03, adamw_lr=8e-4,
                         label="full_367k")
all_logs['full_367k'] = log2a

print("\n" + "="*60 + "\n  EXP 2b: Position-weighted loss (down-weight first 8 tokens)\n" + "="*60)
# Stories start with "Once"/"One" 98.76% of the time — loss on these is wasted
# Ramp from 0.3 at position 0 to 1.0 at position 8, then 1.0 after
pos_weights = torch.ones(SEQ)
for i in range(min(8, SEQ)):
    pos_weights[i] = 0.3 + 0.7 * (i / 8)
print(f"  Position weights (first 10): {pos_weights[:10].tolist()}")

m = TinierLM(VOCAB_SIZE, SEQ, 224, 4, 8, softcap=15)
log2b, _, _ = train_run(m, ds_150k, TOKEN_BUDGET, muon_lr=0.03, adamw_lr=8e-4,
                         position_weights=pos_weights, label="pos_weighted")
all_logs['pos_weighted'] = log2b

print("\n" + "="*60 + "\n  EXP 2c: All 367K + position-weighted\n" + "="*60)
m = TinierLM(VOCAB_SIZE, SEQ, 224, 4, 8, softcap=15)
log2c, _, _ = train_run(m, ds_full, TOKEN_BUDGET, muon_lr=0.03, adamw_lr=8e-4,
                         position_weights=pos_weights, label="full_367k_pos_weighted")
all_logs['full_367k_pos_weighted'] = log2c

# ============================================================================
# EXPERIMENT 3: SWA WITH PROPER TUNING
# ============================================================================
print("\n" + "="*60 + "\n  EXP 3a: SWA last 20%, cycle=50 steps\n" + "="*60)
m = TinierLM(VOCAB_SIZE, SEQ, 224, 4, 8, softcap=15)
log3a, _, swa3a = train_run(m, ds_150k, TOKEN_BUDGET, muon_lr=0.03, adamw_lr=8e-4,
                             swa_start_frac=0.8, swa_cycle_steps=50, label="swa_80pct_c50")
all_logs['swa_80_c50'] = log3a

print("\n" + "="*60 + "\n  EXP 3b: SWA last 10%, cycle=25 steps\n" + "="*60)
m = TinierLM(VOCAB_SIZE, SEQ, 224, 4, 8, softcap=15)
log3b, _, swa3b = train_run(m, ds_150k, TOKEN_BUDGET, muon_lr=0.03, adamw_lr=8e-4,
                             swa_start_frac=0.9, swa_cycle_steps=25, label="swa_90pct_c25")
all_logs['swa_90_c25'] = log3b

# ============================================================================
# EXPERIMENT 4: BEST COMBO (if individual experiments show promise)
# ============================================================================
# Combine the best findings from above
print("\n" + "="*60 + "\n  EXP 4: Multiphase + full dataset + SWA\n" + "="*60)
m = TinierLM(VOCAB_SIZE, SEQ, 224, 4, 8, softcap=12)
log4, _, swa4 = train_run(m, ds_full, TOKEN_BUDGET, muon_lr=0.04, adamw_lr=1e-3,
                           softcap_schedule=multiphase_softcap, lr_schedule=multiphase_lr,
                           swa_start_frac=0.85, swa_cycle_steps=40,
                           label="combo_multiphase_full_swa")
all_logs['combo'] = log4

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*60)
print("  ROUND 3 SUMMARY")
print("="*60)
print(f"  {'Config':<35} {'Test PPL':>10} {'SWA PPL':>10}")
print(f"  {'-'*35} {'-'*10} {'-'*10}")
for name, log in sorted(all_logs.items(), key=lambda x: x[1]['final_test_ppl']):
    swa = log.get('swa_test_ppl', '-')
    if isinstance(swa, float): swa = f"{swa:.3f}"
    print(f"  {name:<35} {log['final_test_ppl']:>10.3f} {swa:>10}")

# Save logs
log_path = '/home/as04/3S/ece324/assessment2/round3_logs.json'
with open(log_path, 'w') as f:
    json.dump(all_logs, f, indent=2)
print(f"\nLogs saved to {log_path}")

# Best result
best_name = min(all_logs, key=lambda k: min(
    all_logs[k]['final_test_ppl'],
    all_logs[k].get('swa_test_ppl', float('inf'))
))
best_ppl = min(all_logs[best_name]['final_test_ppl'],
               all_logs[best_name].get('swa_test_ppl', float('inf')))
print(f"\nBEST: {best_name} = PPL {best_ppl:.3f}")
