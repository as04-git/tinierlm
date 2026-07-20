#!/usr/bin/env python
"""
Round 3 follow-up: SWA (90%, c25) + full 367K stories.
Combines the two clean winners from round 3.
Also saves best model weights for mech interp.
"""
import sys, math, random, time, json, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import torch.utils.data as torch_data, tokenizers, datasets, huggingface_hub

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
# Full dataset — no subsetting
print(f"Full training set: {len(ds['train'])} stories")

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

# ============================================================================
all_logs = {}
save_dir = '/home/as04/3S/ece324/assessment2/checkpoints'
import os; os.makedirs(save_dir, exist_ok=True)

def train_swa(model, dataset, budget, muon_lr=0.03, adamw_lr=8e-4, wd=0.1,
              swa_start_frac=0.9, swa_cycle_steps=25, label=""):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    model = model.to(DEVICE)
    tl, vl, tstl = create_loaders(dataset, batch_size=128)

    muon_p = [p for n,p in model.named_parameters() if p.ndim==2 and 'wte' not in n and 'lm_head' not in n and p.requires_grad]
    adamw_p = [p for n,p in model.named_parameters() if not(p.ndim==2 and 'wte' not in n and 'lm_head' not in n) and p.requires_grad]
    opt_m = torch.optim.Muon(muon_p, lr=muon_lr, momentum=0.95, weight_decay=wd)
    opt_a = torch.optim.AdamW(adamw_p, lr=adamw_lr, betas=(0.9,0.95), weight_decay=wd)
    init_lrs = [(muon_lr,pg) for pg in opt_m.param_groups]+[(adamw_lr,pg) for pg in opt_a.param_groups]

    total_steps = budget//(128*SEQ)+1; warmup=min(100,total_steps//10)
    eval_interval = max(1, total_steps // 10)
    swa_step_start = int(swa_start_frac * total_steps)

    swa_model = None; swa_count = 0
    best_val = float('inf'); best_state = None

    log = {'label': label, 'val_ppl': [], 'muon_lr': muon_lr, 'adamw_lr': adamw_lr}
    progress = ProgressTracker(budget, label)

    model.train(); seen=0; step=0; t0=time.time()

    while seen < budget:
        for x,y in tl:
            if seen >= budget: break
            x,y=x.to(DEVICE),y.to(DEVICE)
            loss=F.cross_entropy(model(x).reshape(-1,VOCAB_SIZE),y.reshape(-1),ignore_index=PAD_ID)
            opt_m.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt_m.step(); opt_a.step()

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
                    alpha = 1.0 / swa_count
                    for sp, mp in zip(swa_model.parameters(), model.parameters()):
                        sp.data.mul_(1 - alpha).add_(mp.data, alpha=alpha)

            step+=1; seen+=x.numel()
            progress.update(seen, f"loss={loss.item():.3f}")

            if step % eval_interval == 0:
                vppl = calculate_perplexity(model, vl)
                log['val_ppl'].append({'step': step, 'tokens': seen, 'ppl': round(vppl, 4)})
                if vppl < best_val:
                    best_val = vppl
                    best_state = copy.deepcopy(model.state_dict())
                print(f"  [{label}] EVAL step={step} val_ppl={vppl:.3f} best={best_val:.3f} ({time.time()-t0:.0f}s)")
                sys.stdout.flush()
                model.train()

    # Final evals
    tppl = calculate_perplexity(model, tstl)
    vppl = calculate_perplexity(model, vl)
    log['final_test_ppl'] = round(tppl, 4)
    log['final_val_ppl'] = round(vppl, 4)
    print(f"  [{label}] Final model: test_ppl={tppl:.3f} val_ppl={vppl:.3f}")

    # Save final model weights
    torch.save(model.state_dict(), os.path.join(save_dir, f'{label}_final.pt'))

    # SWA eval
    if swa_model is not None:
        swa_tppl = calculate_perplexity(swa_model, tstl)
        swa_vppl = calculate_perplexity(swa_model, vl)
        log['swa_test_ppl'] = round(swa_tppl, 4)
        log['swa_val_ppl'] = round(swa_vppl, 4)
        print(f"  [{label}] SWA model: test_ppl={swa_tppl:.3f} val_ppl={swa_vppl:.3f} ({swa_count} checkpoints)")
        torch.save(swa_model.state_dict(), os.path.join(save_dir, f'{label}_swa.pt'))

    # Save best checkpoint (by val ppl during training)
    if best_state is not None:
        torch.save(best_state, os.path.join(save_dir, f'{label}_best_val.pt'))

    # Save config for reproducibility
    config = {'d': 224, 'h': 4, 'n': 8, 'softcap': 15.0, 'muon_lr': muon_lr,
              'adamw_lr': adamw_lr, 'wd': wd, 'swa_start_frac': swa_start_frac,
              'swa_cycle_steps': swa_cycle_steps, 'dataset_size': len(dataset['train'])}
    with open(os.path.join(save_dir, f'{label}_config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    sys.stdout.flush()
    return log, model, swa_model

# ============================================================================
# RUN: SWA + full 367K
# ============================================================================
print("="*60 + "\n  SWA (90%, c25) + Full 367K stories\n" + "="*60)
m = TinierLM(VOCAB_SIZE, SEQ, 224, 4, 8, softcap=15)
print(f"  Params: {count_params(m):,}")
log1, model1, swa1 = train_swa(m, ds, TOKEN_BUDGET, muon_lr=0.03, adamw_lr=8e-4,
                                 swa_start_frac=0.9, swa_cycle_steps=25,
                                 label="swa90_c25_367k")
all_logs['swa90_c25_367k'] = log1

# Also try: slightly different SWA params (earlier start, shorter cycle)
print("\n" + "="*60 + "\n  SWA (85%, c20) + Full 367K stories\n" + "="*60)
m = TinierLM(VOCAB_SIZE, SEQ, 224, 4, 8, softcap=15)
log2, model2, swa2 = train_swa(m, ds, TOKEN_BUDGET, muon_lr=0.03, adamw_lr=8e-4,
                                 swa_start_frac=0.85, swa_cycle_steps=20,
                                 label="swa85_c20_367k")
all_logs['swa85_c20_367k'] = log2

# Summary
print("\n" + "="*60)
print("  SWA + 367K RESULTS")
print("="*60)
for name, log in sorted(all_logs.items(), key=lambda x: min(x[1]['final_test_ppl'], x[1].get('swa_test_ppl', float('inf')))):
    swa_ppl = log.get('swa_test_ppl', '-')
    if isinstance(swa_ppl, float): swa_ppl = f"{swa_ppl:.3f}"
    print(f"  {name:<25} final={log['final_test_ppl']:.3f}  SWA={swa_ppl}")

# Save logs
with open('/home/as04/3S/ece324/assessment2/swa_367k_logs.json', 'w') as f:
    json.dump(all_logs, f, indent=2)
print(f"\nCheckpoints saved to {save_dir}/")
print("Logs saved to swa_367k_logs.json")
