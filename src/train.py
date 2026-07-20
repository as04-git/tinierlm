#!/usr/bin/env python
"""
Config-driven trainer for TinierLM.

This is the distilled, single-entry-point version of the ~19 sweep scripts in
`sweeps/original_runs/`. Every headline run in the README is reproducible by
setting flags on this script. The winning configuration is:

    python src/train.py --optimizer soap --lr 0.03 --xsa \
        --d 224 --heads 4 --layers 8 --softcap 15 --batch-size 128

Training respects a hard token budget (default 30M) rather than an epoch count,
matching the ECE324 constraint. Per-step metrics (loss, lr, tokens) and periodic
validation perplexities are written to a JSON log. Both the final weights and a
Stochastic-Weight-Averaged (SWA) snapshot are saved.

Optimizers exposed here:
  - soap  : the SOAP reference implementation vendored in src/soap.py
  - adamw : torch.optim.AdamW (the no-tricks baseline reference)

The broader sweep also benchmarked Muon, PSGD, Scion, MOP, Lion, AdaptiveMuon
and REKLS via NVIDIA's Emerging-Optimizers package; those runs are preserved as
the original scripts under sweeps/original_runs/ and are not re-plumbed here.
"""
import os
import sys
import math
import time
import json
import copy
import random
import argparse

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import TinierLM, count_params
from data import (
    load_tokenizer,
    load_dataset,
    create_loaders,
    VOCAB_SIZE,
    SEQ,
)
from soap import SOAP

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ProgressTracker:
    def __init__(self, total, label="", interval=30):
        self.total = total
        self.label = label
        self.interval = interval
        self.t0 = time.time()
        self.last_print = 0

    def update(self, current, extra=""):
        now = time.time()
        if now - self.last_print < self.interval and current < self.total:
            return
        self.last_print = now
        pct = 100 * current / self.total
        elapsed = now - self.t0
        eta = (elapsed / max(current, 1)) * (self.total - current)
        print(f"  [{self.label}] {pct:.0f}% | {elapsed:.0f}s | ETA {eta:.0f}s {extra}")
        sys.stdout.flush()


def perplexity(model, loader, pad_id):
    model.eval()
    losses = []
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            l = F.cross_entropy(
                model(x).reshape(-1, VOCAB_SIZE), y.reshape(-1), ignore_index=pad_id
            )
            losses.append(l.item())
    return math.exp(sum(losses) / len(losses))


def build_optimizer(kind, model, lr):
    if kind == "soap":
        return SOAP(
            model.parameters(),
            lr=lr,
            betas=(0.9, 0.95),
            shampoo_beta=0.95,
            weight_decay=0.1,
            precondition_frequency=2,
        )
    if kind == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1
        )
    raise ValueError(f"unknown optimizer: {kind}")


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {torch.cuda.get_device_name()} | VRAM: {p.total_memory/1e9:.1f}GB")

    tokenizer = load_tokenizer()
    pad_id = tokenizer.token_to_id("[PAD]")
    ds = load_dataset()
    if args.train_subset > 0:
        ds = {k: v for k, v in ds.items()}
        ds["train"] = ds["train"].select(range(min(args.train_subset, len(ds["train"]))))
    print(f"Training set: {len(ds['train'])} stories")

    tl, vl, tstl = create_loaders(ds, tokenizer, batch_size=args.batch_size)

    model = TinierLM(
        VOCAB_SIZE, SEQ, args.d, args.heads, args.layers,
        softcap=args.softcap, use_xsa=args.xsa,
    ).to(DEVICE)
    print(f"Params: {count_params(model):,}")

    opt = build_optimizer(args.optimizer, model, args.lr)
    init_lr = args.lr

    budget = args.token_budget
    total_steps = budget // (args.batch_size * SEQ) + 1
    warmup = min(100, total_steps // 10)
    eval_interval = max(1, total_steps // 10)
    swa_step_start = int(args.swa_start_frac * total_steps)

    swa_model, swa_count = None, 0
    log = {"config": vars(args), "steps": [], "val_ppl": []}
    progress = ProgressTracker(budget, args.label)

    model.train()
    seen, step, t0 = 0, 0, time.time()
    while seen < budget:
        for x, y in tl:
            if seen >= budget:
                break
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = F.cross_entropy(
                model(x).reshape(-1, VOCAB_SIZE), y.reshape(-1), ignore_index=pad_id
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_val = loss.item()

            # cosine LR with linear warmup, floor at 10% of peak
            if step < warmup:
                lr_mult = (step + 1) / warmup
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                lr_mult = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
            cur_lr = init_lr * lr_mult
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            # SWA: start late, average every swa_cycle_steps
            if step >= swa_step_start:
                if swa_model is None:
                    swa_model = copy.deepcopy(model)
                    swa_count = 1
                elif (step - swa_step_start) % args.swa_cycle_steps == 0:
                    swa_count += 1
                    a = 1.0 / swa_count
                    for sp, mp in zip(swa_model.parameters(), model.parameters()):
                        sp.data.mul_(1 - a).add_(mp.data, alpha=a)

            step += 1
            seen += x.numel()
            log["steps"].append(
                {"step": step, "tokens": seen, "loss": round(loss_val, 5), "lr": round(cur_lr, 6)}
            )
            progress.update(seen, f"loss={loss_val:.3f}")

            if step % eval_interval == 0:
                vppl = perplexity(model, vl, pad_id)
                log["val_ppl"].append({"step": step, "tokens": seen, "ppl": round(vppl, 4)})
                print(f"  [{args.label}] EVAL step={step} val_ppl={vppl:.3f} ({time.time()-t0:.0f}s)")
                sys.stdout.flush()
                model.train()

    os.makedirs(args.out_dir, exist_ok=True)
    tppl = perplexity(model, tstl, pad_id)
    vppl = perplexity(model, vl, pad_id)
    log["final_test_ppl"] = round(tppl, 4)
    log["final_val_ppl"] = round(vppl, 4)
    print(f"  [{args.label}] Final: test={tppl:.3f} val={vppl:.3f}")
    torch.save(model.state_dict(), os.path.join(args.out_dir, f"{args.label}_final.pt"))

    if swa_model is not None:
        st = perplexity(swa_model, tstl, pad_id)
        sv = perplexity(swa_model, vl, pad_id)
        log["swa_test_ppl"] = round(st, 4)
        log["swa_val_ppl"] = round(sv, 4)
        print(f"  [{args.label}] SWA: test={st:.3f} val={sv:.3f} ({swa_count} ckpts)")
        torch.save(swa_model.state_dict(), os.path.join(args.out_dir, f"{args.label}_swa.pt"))

    with open(os.path.join(args.out_dir, f"{args.label}_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(f"Log saved to {os.path.join(args.out_dir, args.label + '_log.json')}")
    return log


def build_argparser():
    p = argparse.ArgumentParser(description="Train TinierLM under a token budget.")
    p.add_argument("--optimizer", choices=["soap", "adamw"], default="soap")
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--token-budget", type=int, default=30_000_000)
    p.add_argument("--d", type=int, default=224, help="model width")
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--softcap", type=float, default=15.0, help="logit soft-cap; 0 disables")
    p.add_argument("--xsa", action="store_true", help="enable Exclusive Self-Attention")
    p.add_argument("--swa-start-frac", type=float, default=0.9)
    p.add_argument("--swa-cycle-steps", type=int, default=25)
    p.add_argument("--train-subset", type=int, default=0, help="0 = use full training set")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--label", default="tinierlm")
    return p


if __name__ == "__main__":
    train(build_argparser().parse_args())
