# TinierLM

A 4.98M-parameter decoder-only transformer trained on
[TinyStories](https://huggingface.co/datasets/ChemCogLab/tinier_stories) under a
**hard 30M-token budget** on a single 8GB consumer GPU (RTX 4070 Laptop). Built
for the ECE324 (University of Toronto) token-budgeted language-modelling
exercise.

The point of the exercise was not raw scale but *sample efficiency*: given a
fixed, small amount of data and a tiny parameter count, how low can you push
test perplexity? The work here is a systematic optimizer-and-method sweep — over
ten optimizers across roughly six rounds — keeping only the techniques that
survived ablation and discarding the ones that looked good on paper but hurt at
this scale.

## Result

In the class-wide final test-perplexity ranking, this model **placed 2nd**:

| Rank | Entry | Test PPL | Params |
| ---- | ----- | -------- | ------ |
| 1 | hongdaniel | 3.0268 | 4,148,288 |
| **2** | **shrivastavaaryan (this repo)** | **3.0700** | **4,979,072** |
| 3 | mlaikinour | 3.5800 | — |

The full-marks threshold for the exercise was PPL ≤ 33; the final model beats it
by roughly 10×.

> **Note on the internal number.** The local training logs report a best
> Stochastic-Weight-Averaged (SWA) test perplexity of **3.062** for the winning
> configuration. That is an *internal evaluation figure* measured by this
> repository's own eval loop; it is distinct from the **3.0700** figure recorded
> in the official course ranking (which is the number of record). The exact
> source of the small gap (evaluation harness or checkpoint selection) was not
> recorded at the time; the official 3.0700 should be treated as authoritative.

## The model

`src/model.py`. A pre-norm decoder-only transformer, 4,979,072 parameters:

| Setting | Value |
| ------- | ----- |
| width `d` | 224 |
| heads | 4 |
| layers | 8 |
| vocab (BPE) | 512 |
| max sequence | 195 (196 with shift) |
| normalisation | RMSNorm |
| attention | fused QKV, no bias, `F.scaled_dot_product_attention` (causal) |
| positional | learnable absolute embeddings |
| output head | tied to token embedding |
| logit soft-cap | 15 |
| Exclusive Self-Attention (XSA) | on |

Design choices that survived ablation:

- **Logit soft-capping** (`softcap * tanh(logits / softcap)`) — the single
  largest win in the whole study (see below).
- **Exclusive Self-Attention (XSA)** — subtract, from each attention output, its
  component along the normalised value direction. Costs zero parameters and gave
  a small, consistent improvement.
- **Stochastic Weight Averaging (SWA)** over the last ~10% of training.
- **RMSNorm, fused QKV, weight tying, no biases** — standard small-model hygiene
  that each paid for itself.

## Method story

The headline number is the end of a search, not a single lucky run. The rounds,
roughly in order (originals preserved under `sweeps/original_runs/`, see
`sweeps/README.md`):

1. **Architecture/scale search** — find the best shape at ~5M params under the
   budget (`ex4_scale_test.py`).
2. **Method A/B screen** — port ideas from the open-source
   [`qlabs-eng/slowrun`](https://github.com/qlabs-eng/slowrun) NanoGPT benchmark
   and test them one at a time: SwiGLU, U-Net skip connections, residual-lambdas,
   norm-embed, EMA, weight-decay schedules, and logit soft-capping
   (`ex4_ab_test.py`).
3. **Schedule + dataset tricks** — multi-phase LR/soft-cap schedules,
   position-weighted loss, 150K vs full 367K training set (`ex4_round3.py`).
4. **SWA tuning** on the full training set (`ex4_swa_367k.py`).
5. **Optimizer sweep** — SOAP, Muon, PSGD, Scion, MOP, Lion, AdaptiveMuon, REKLS
   via NVIDIA's Emerging-Optimizers, plus a standalone SOAP and a Gauss-Newton
   experiment (`ex4_optimizer_sweep.py`, `ex4_true_lwgn.py`).
6. **Winning combination** — SOAP + XSA at the best LRs (`ex4_colab_soap_xsa.py`).

### What worked (and what didn't)

Negative results were recorded as carefully as the wins.

**Method ablation** (screened at 10M tokens; percentages vs the no-tricks baseline):

| Technique | Effect | Kept? |
| --------- | ------ | ----- |
| Logit soft-capping | **−37.8%** perplexity (24.62 → 15.30) | ✅ |
| Exclusive Self-Attention (XSA) | small consistent gain, 0 params | ✅ |
| SWA (last ~10%) | ≈ −2.4% (3.351 → 3.260 on the full-data run) | ✅ |
| SwiGLU activation | worse at 5M scale | ❌ |
| U-Net skip connections | worse at 5M scale | ❌ |
| Residual-lambdas | worse at 5M scale | ❌ |
| EMA / high weight-decay / WD schedule | no gain over plain soft-cap | ❌ |

**Optimizer comparison** (4.98M model, 30M tokens, full 367K set, all with XSA +
soft-cap + SWA, BS=128, single RTX 4070 8GB):

| Optimizer | Final test PPL | SWA test PPL |
| --------- | -------------- | ------------ |
| **SOAP (`soap.py`) lr=0.03** | 3.122 | **3.062** |
| SOAP (`soap.py`) lr=0.02 | 3.104 | 3.064 |
| SOAP (`soap.py`) lr=0.01 | 3.128 | 3.103 |
| Muon lr=0.03 | 3.261 | 3.203 |
| NVIDIA SOAP lr=0.01 | 3.216 | 3.188 |
| NVIDIA Muon lr=0.03 | 3.334 | 3.276 |
| AdaptiveMuon lr=0.001 | 3.337 | 3.325 |
| Scion lr=0.1 | — | 4.831 |
| PSGD (best LR) | — | ≈ 29 |

The takeaway that drove the final choice: **SOAP beat Muon** at this scale
(≈ 3.10 vs ≈ 3.26 in these sweeps), so SOAP was chosen for the submitted model.

**The overall arc:** a no-tricks AdamW baseline sits at **12.73** test perplexity
at 30M tokens; the final SOAP + XSA + soft-cap + SWA model reaches **3.06**
internally / **3.07** officially.

## Repository layout

```
src/
  model.py    TinierLM definition (RMSNorm, XSA attention, soft-cap)
  data.py     TinyStories loading + sequence packing (dataset pulled from HF)
  train.py    config-driven trainer (token budget, cosine LR, SWA, JSON logging)
  soap.py     SOAP optimizer — THIRD-PARTY reference impl, see attribution below
sweeps/
  original_runs/   the original standalone sweep scripts (historical record)
  README.md        round-by-round map of the search
results/
  soap_xsa_sweep.log     headline SOAP+XSA sweep (the winning run)
  round3_schedule.log    schedule/dataset-trick round
  round3_logs.json       per-step val curves for round 3
  swa_367k_logs.json     SWA runs on the full training set
checkpoints/
  tinierlm_soap_xsa_swa.pt   the winning SWA checkpoint (4.98M params, ~19MB)
```

## Reproduction

Requires a CUDA GPU with ~8GB VRAM (the winning runs took ~7–8 minutes each on an
RTX 4070 Laptop). The dataset and BPE tokenizer are downloaded automatically from
the Hugging Face Hub on first run — no data is vendored here.

```bash
pip install -r requirements.txt

# Winning configuration (SOAP + XSA + soft-cap + SWA, full 30M-token budget)
python src/train.py --optimizer soap --lr 0.03 --xsa \
    --d 224 --heads 4 --layers 8 --softcap 15 --batch-size 128 \
    --label tinierlm_soap_xsa

# No-tricks AdamW baseline for comparison (soft-cap and XSA off)
python src/train.py --optimizer adamw --lr 3e-3 --softcap 0 \
    --label baseline_adamw
```

`train.py --help` lists every knob. Both the final and SWA checkpoints, plus a
per-step JSON log, are written to `--out-dir` (default `checkpoints/`).

### Loading the released checkpoint

```python
import torch
from src.model import TinierLM
model = TinierLM(vocab=512, seq=195, d=224, h=4, n=8, softcap=15.0, use_xsa=True)
sd = torch.load("checkpoints/tinierlm_soap_xsa_swa.pt", map_location="cpu", weights_only=True)
model.load_state_dict(sd)
model.eval()
```

## Attribution

- **`src/soap.py`** is the public reference implementation of **SOAP** (Vyas,
  Morwani, et al., *"SOAP: Improving and Stabilizing Shampoo using Adam"*,
  2024/2025, [arXiv:2409.11321](https://arxiv.org/abs/2409.11321),
  code at [github.com/nikhilvyas/SOAP](https://github.com/nikhilvyas/SOAP)). It
  is vendored unmodified for reproducibility and is the only file here not
  written by the repository author.
- Several method-ablation ideas (SwiGLU, U-Net skips, and the general
  fixed-data / lowest-loss framing) were adapted and re-tested from the
  open-source [`qlabs-eng/slowrun`](https://github.com/qlabs-eng/slowrun)
  NanoGPT benchmark.
- Muon, PSGD, Scion, MOP, Lion, AdaptiveMuon and REKLS were benchmarked via
  NVIDIA's [Emerging-Optimizers](https://github.com/NVIDIA/Emerging-Optimizers).
- Dataset: `ChemCogLab/tinier_stories` on the Hugging Face Hub (a TinyStories
  variant; TinyStories is by Eldan & Li, 2023).

Everything under `src/` other than `soap.py`, and all of `sweeps/`, is original
work by the repository author.

## License

MIT — see [LICENSE](LICENSE). The MIT license covers the original code in this
repository; `src/soap.py` is from [nikhilvyas/SOAP](https://github.com/nikhilvyas/SOAP) (MIT license).
