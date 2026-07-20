#!/usr/bin/env python
"""
Colab: SOAP + XSA combo experiment.
Uses the real SOAP optimizer from soap.py.
Tests SOAP+XSA at lr=0.01 and lr=0.03 (the two best LRs from prior sweep).
"""
import sys, os, math, random, time, json, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as torch_data
import tokenizers, datasets, huggingface_hub
from soap import SOAP  # real SOAP optimizer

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

def train_run(model, dataset, budget, soap_lr=0.01, batch_size=128,
              swa_start_frac=0.9, swa_cycle_steps=25, label=""):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    model = model.to(DEVICE)
    tl, vl, tstl = create_loaders(dataset, batch_size=batch_size)

    opt = SOAP(model.parameters(), lr=soap_lr, betas=(0.9, 0.95),
               shampoo_beta=0.95, weight_decay=0.1, precondition_frequency=2)
    init_lr = soap_lr

    total_steps = budget//(batch_size*SEQ)+1; warmup=min(100,total_steps//10)
    eval_interval = max(1, total_steps // 10)
    swa_step_start = int(swa_start_frac * total_steps)

    swa_model = None; swa_count = 0
    log = {'label': label, 'val_ppl': []}
    progress = ProgressTracker(budget, label)

    model.train(); seen=0; step=0; t0=time.time()

    while seen < budget:
        for x,y in tl:
            if seen >= budget: break
            x,y=x.to(DEVICE),y.to(DEVICE)

            loss=F.cross_entropy(model(x).reshape(-1,VOCAB_SIZE),y.reshape(-1),ignore_index=PAD_ID)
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
            for pg in opt.param_groups:
                pg['lr'] = init_lr * lr_mult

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

            if step % eval_interval == 0:
                vppl = calculate_perplexity(model, vl)
                log['val_ppl'].append({'step': step, 'tokens': seen, 'ppl': round(vppl, 4)})
                print(f"  [{label}] EVAL step={step} val_ppl={vppl:.3f} ({time.time()-t0:.0f}s)")
                sys.stdout.flush()
                model.train()

    tppl = calculate_perplexity(model, tstl)
    vppl = calculate_perplexity(model, vl)
    log['final_test_ppl'] = round(tppl, 4)
    log['final_val_ppl'] = round(vppl, 4)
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
all_logs = {}

# --- SOAP + XSA LR sweep at BS=128 (baseline batch size) ---
for lr in [0.01, 0.02, 0.03]:
    tag = f"soap_lr{lr}_xsa_bs128"
    print(f"\n{'='*60}\n  SOAP lr={lr} + XSA, BS=128\n{'='*60}")
    m = TinierLM(VOCAB_SIZE, SEQ, 224, 4, 8, softcap=15, use_xsa=True)
    if lr == 0.01: print(f"  Params: {count_params(m):,}")
    all_logs[tag] = train_run(m, ds, TOKEN_BUDGET, soap_lr=lr, label=tag)

# --- SOAP + XSA at larger batch sizes (better curvature estimates) ---
# SOAP and Muon benefit from larger batches: more samples → better 2nd-order info
for bs, lr in [(256, 0.03), (256, 0.04), (512, 0.03), (512, 0.05)]:
    tag = f"soap_lr{lr}_xsa_bs{bs}"
    print(f"\n{'='*60}\n  SOAP lr={lr} + XSA, BS={bs}\n{'='*60}")
    m = TinierLM(VOCAB_SIZE, SEQ, 224, 4, 8, softcap=15, use_xsa=True)
    all_logs[tag] = train_run(m, ds, TOKEN_BUDGET, soap_lr=lr, batch_size=bs, label=tag)

# Summary
print("\n" + "="*60)
print("  SOAP + XSA RESULTS")
print("="*60)
print(f"  {'Config':<25} {'Test PPL':>10} {'SWA PPL':>10}")
print(f"  {'-'*25} {'-'*10} {'-'*10}")
for name, log in sorted(all_logs.items(), key=lambda x: min(x[1]['final_test_ppl'], x[1].get('swa_test_ppl', float('inf')))):
    swa = log.get('swa_test_ppl', '-')
    if isinstance(swa, float): swa = f"{swa:.3f}"
    print(f"  {name:<25} {log['final_test_ppl']:>10.3f} {swa:>10}")

with open('./soap_xsa_logs.json', 'w') as f:
    json.dump(all_logs, f, indent=2)
print(f"\nLogs saved to soap_xsa_logs.json")
