# Sweep scripts

`src/train.py` is the distilled, config-driven trainer that reproduces any
headline run. The scripts here in `original_runs/` are the **original standalone
sweep scripts** as they were actually run — kept as the historical record of the
search. Each is self-contained (it redefines the model inline), which is why
they are near-duplicates; the shared logic has since been factored into `src/`.

This is a curated subset chosen to show the distinct rounds; the full study ran
roughly 19 such scripts across the rounds below.

| Round | Script | What it explored |
| ----- | ------ | ---------------- |
| 1 — architecture | `ex4_scale_test.py` | best model shape at ~5M params under the budget |
| 2 — method A/B | `ex4_ab_test.py` | SwiGLU, U-Net skips, residual-lambdas, norm-embed, EMA, WD schedules, soft-capping (ideas ported from `qlabs-eng/slowrun`) |
| 3 — schedule/data | `ex4_round3.py` | multi-phase LR + soft-cap schedules, position-weighted loss, 150K vs full 367K |
| 4 — SWA | `ex4_swa_367k.py` | SWA start-fraction / cycle tuning on the full training set |
| 5 — optimizers | `ex4_optimizer_sweep.py` | SOAP, PSGD, Muon, Scion, MOP, Lion, AdaptiveMuon, REKLS (NVIDIA Emerging-Optimizers) |
| 5b — 2nd order | `ex4_true_lwgn.py` | layerwise Gauss-Newton experiment (did not beat SOAP) |
| 6 — winner | `ex4_colab_soap_xsa.py` | SOAP + XSA at the best LRs — the submitted model |
| bonus | `ex4_speed_v2.py` | CPU inference-throughput track (separate sub-task) |

Scripts in rounds 5 and 5b import NVIDIA's
[Emerging-Optimizers](https://github.com/NVIDIA/Emerging-Optimizers) package,
which is not a dependency of `src/`. They are preserved for provenance, not as
part of the reproducible pipeline; the reproducible SOAP path lives in
`src/train.py` + `src/soap.py`.
