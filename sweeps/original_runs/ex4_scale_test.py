#!/usr/bin/env python
"""Find optimal model config at ~5M params, then run 30M with Muon+softcap."""
import math, random, textwrap, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import torch.utils.data as torch_data, tqdm.auto as tqdm, tokenizers, datasets, huggingface_hub

SEED = 42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
REPO_ID = "ChemCogLab/tinier_stories"
TOKENIZER_FILE = "tinier_stories_bpe_512.json"
MAX_SEQ_LENGTH = 196; VOCAB_SIZE = 512
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOKEN_BUDGET = 30_000_000; MAX_PARAMS = 5_000_000

tokenizer_path = huggingface_hub.hf_hub_download(repo_id=REPO_ID, filename=TOKENIZER_FILE, repo_type="dataset")
tokenizer = tokenizers.Tokenizer.from_file(tokenizer_path)
PAD_ID = tokenizer.token_to_id("[PAD]"); BOS_ID = tokenizer.token_to_id("[BOS]")
ds = datasets.load_dataset(REPO_ID); ds['train'] = ds['train'].select(range(150000))

def clean_bpe_decode(tok, ids):
    return "".join([tok.id_to_token(i) for i in ids if i != PAD_ID]).replace("Ġ"," ").replace("Ċ","\n").strip()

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
    def __init__(self, vocab=512, seq=195, d=128, h=4, n=2):
        super().__init__()
        self.wte=nn.Embedding(vocab,d)
        self.wpe=nn.Parameter(torch.zeros(1,seq,d)); nn.init.normal_(self.wpe,std=0.02)
        self.blocks=nn.ModuleList([Block(d,h) for _ in range(n)])
        self.ln_f=RMSNorm(d); self.lm_head=nn.Linear(d,vocab,bias=False)
        self.lm_head.weight=self.wte.weight
    def forward(self, idx):
        B,T=idx.size(); x=self.wte(idx)+self.wpe[:,:T,:]
        for b in self.blocks: x=b(x)
        logits = self.lm_head(self.ln_f(x))
        return 15*torch.tanh(logits/15)  # softcap

def count_params(m):
    return sum(p.numel() for p in set(m.parameters()) if p.requires_grad)

# ============================================================================
# STEP 1: Find configs near 5M params
# ============================================================================
print("="*60)
print("  PARAMETER SEARCH: maximize params within 5M budget")
print("="*60)

configs = []
for d in [192, 224, 256, 288, 320, 384]:
    for n in [2, 3, 4, 5, 6, 8]:
        for h in [4, 8]:
            if d % h != 0: continue
            m = TinierLM(VOCAB_SIZE, MAX_SEQ_LENGTH-1, d, h, n)
            p = count_params(m)
            if p <= MAX_PARAMS:
                configs.append((p, d, h, n))
                del m

configs.sort(reverse=True)
print(f"\n  Top configs (closest to 5M):")
for p, d, h, n in configs[:10]:
    print(f"    d={d:>3}, h={h}, n={n} => {p:>10,} params ({p/MAX_PARAMS*100:.1f}%)")

# ============================================================================
# STEP 2: A/B test top configs at 10M tokens
# ============================================================================
print("\n" + "="*60)
print("  A/B: Top configs @ 10M tokens with Muon+softcap")
print("="*60)

def train(model, budget, label=""):
    torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
    n_p = count_params(model)
    print(f"\n  {label} | {n_p:,} params")
    model = model.to(DEVICE)
    tl,vl,tstl = create_loaders(ds, batch_size=128)
    # Muon + AdamW split
    muon_p = [p for n,p in model.named_parameters() if p.ndim==2 and 'wte' not in n and 'lm_head' not in n and p.requires_grad]
    adamw_p = [p for n,p in model.named_parameters() if not(p.ndim==2 and 'wte' not in n and 'lm_head' not in n) and p.requires_grad]
    opt_m = torch.optim.Muon(muon_p, lr=0.02, momentum=0.95, weight_decay=0.1)
    opt_a = torch.optim.AdamW(adamw_p, lr=6e-4, betas=(0.9,0.95), weight_decay=0.1)
    total_steps = budget//(128*(MAX_SEQ_LENGTH-1))+1; warmup=min(100,total_steps//10)
    init_lrs = [(0.02,pg) for pg in opt_m.param_groups]+[(6e-4,pg) for pg in opt_a.param_groups]
    model.train(); seen=0; step=0
    pbar=tqdm.tqdm(total=budget,desc=label[:25],leave=False)
    while seen<budget:
        for x,y in tl:
            if seen>=budget: break
            x,y=x.to(DEVICE),y.to(DEVICE)
            loss=F.cross_entropy(model(x).reshape(-1,VOCAB_SIZE),y.reshape(-1))
            opt_m.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt_m.step(); opt_a.step()
            if step<warmup: m=((step+1)/warmup)
            else: pr=(step-warmup)/max(1,total_steps-warmup); m=0.1+0.9*0.5*(1+math.cos(math.pi*pr))
            for il,pg in init_lrs: pg['lr']=il*m
            step+=1; seen+=x.numel(); pbar.update(x.numel())
            if step%200==0: pbar.set_postfix({'loss':f"{loss.item():.3f}"})
    pbar.close()
    model.eval(); losses=[]
    with torch.inference_mode():
        for x,y in tstl:
            x,y=x.to(DEVICE),y.to(DEVICE)
            l=F.cross_entropy(model(x).reshape(-1,VOCAB_SIZE),y.reshape(-1),ignore_index=PAD_ID)
            losses.append(l.item())
    ppl=math.exp(sum(losses)/len(losses))
    print(f"    Test PPL: {ppl:.2f}")
    return ppl, model

# Test top 5 configs at 10M
ab_results = {}
# Current winner for reference
ab_results['current_d256_h8_n4'] = (3329024, 3.58)  # from previous 30M run

for p, d, h, n in configs[:5]:
    key = f"d{d}_h{h}_n{n}"
    m = TinierLM(VOCAB_SIZE, MAX_SEQ_LENGTH-1, d, h, n)
    ppl, _ = train(m, 10_000_000, label=f"{key} ({p:,}p)")
    ab_results[key] = (p, ppl)

print("\n" + "="*60)
print("  CONFIG COMPARISON @ 10M tokens")
print("="*60)
for k,(p,ppl) in sorted(ab_results.items(), key=lambda x:x[1][1]):
    print(f"  {k:<25} {p:>10,} params  PPL={ppl:.2f}")

# ============================================================================
# STEP 3: 30M run with best config
# ============================================================================
best_key = min([(k,v) for k,v in ab_results.items() if k!='current_d256_h8_n4'],
               key=lambda x:x[1][1])
print(f"\n  Best new config: {best_key[0]} (10M PPL={best_key[1][1]:.2f})")

bk = best_key[0]
parts = bk.split('_')
d = int(parts[0][1:]); h = int(parts[1][1:]); n = int(parts[2][1:])

print(f"\n{'='*60}")
print(f"  FINAL 30M RUN: {bk} ({best_key[1][0]:,} params)")
print(f"{'='*60}")

m = TinierLM(VOCAB_SIZE, MAX_SEQ_LENGTH-1, d, h, n)
final_ppl, final_model = train(m, TOKEN_BUDGET, label=f"30M: {bk}")

# Also run current winner at 30M for fair comparison
print(f"\n{'='*60}")
print(f"  COMPARISON 30M RUN: d256_h8_n4 (3,329,024 params)")
print(f"{'='*60}")
m2 = TinierLM(VOCAB_SIZE, MAX_SEQ_LENGTH-1, 256, 8, 4)
current_ppl, _ = train(m2, TOKEN_BUDGET, label="30M: d256_h8_n4 (current)")

print(f"\n{'='*60}")
print(f"  RESULTS")
print(f"{'='*60}")
print(f"  Current (d256,h8,n4, 3.3M):  PPL {current_ppl:.2f}")
print(f"  Scaled  ({bk}, {best_key[1][0]/1e6:.1f}M):  PPL {final_ppl:.2f}")
print(f"  Delta: {((final_ppl/current_ppl)-1)*100:+.1f}%")

# Generate stories with best model
def generate(model, prompt, max_new=60):
    model.eval()
    enc = torch.tensor(tokenizer.encode(prompt).ids, device=DEVICE).unsqueeze(0)
    with torch.inference_mode():
        for _ in range(max_new):
            logits = model(enc[:,-195:])[:,-1,:]/0.8
            tok = torch.multinomial(F.softmax(logits,dim=-1),1)
            enc = torch.cat((enc,tok),1)
            if tok.item()==PAD_ID: break
    return textwrap.fill(clean_bpe_decode(tokenizer, enc[0].tolist()), 88)

print(f"\nGen 1: {generate(final_model, 'Once upon a time, a brave cat')}")
print(f"\nGen 2: {generate(final_model, 'The scientist looked at the')}")
