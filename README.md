# RareFed

**Federated averaging is blind to rare targets when it weights every client by sample size.**

The labels that matter often live on only a few clients. RareFed is the cheapest fix that actually moves that geometry: each client sends a binned label histogram once; the server reweights by a floor-smoothed divergence from the mixture; the rest of the loop is ordinary FedAvg.

> **Optional supplementary material** — [`supplement/supplementary material.pdf`](supplement/supplementary%20material.pdf)
>
> Full proofs, the two-point construction note, communication accounting, and the hyperparameter table. The submitted PDF is self-contained; this file is extra.

<p align="center">
  <a href="supplement/supplementary%20material.pdf"><strong>Optional supplement (PDF)</strong></a>
  &nbsp;·&nbsp;
  <a href="#quick-start"><strong>Quick start</strong></a>
  &nbsp;·&nbsp;
  <a href="#reproduce-the-tables"><strong>Reproduce the tables</strong></a>
  &nbsp;·&nbsp;
  <a href="#layout"><strong>Layout</strong></a>
</p>

---

## The picture

Most sites observe a common biomarker range. A few specialized clinics see the tail. Sample-size averaging treats those clinics as interchangeable with everyone else. A one-shot label mix is enough to stop doing that.

<p align="center">
  <img src="figures/Figure_1_rare-target_v3.png" alt="Rare-target dilution: skewed client densities, FedAvg sample-size averaging, and RareFed histogram reweighting" width="100%">
</p>
<p align="center"><em>(a)</em> The tail lives on a few clients.&nbsp;&nbsp;<em>(b)</em> FedAvg attenuates that signal by 1/<em>K</em>.&nbsp;&nbsp;<em>(c)</em> A histogram exchange restores it.</p>

<p align="center">
  <img src="figures/Figure_2_rarefed_pipeline7.png" alt="RareFed loop: one histogram exchange, floor-smoothed mixture-KL weights, then FedAvg-style local SGD and weighted aggregation" width="100%">
</p>
<p align="center">RareFed keeps local training as in FedAvg; only the aggregation weights change after the one-shot histogram exchange.</p>

<p align="center">
  <img src="figures/Figure_3a_ksweep.png" alt="Synthetic-Skew rare-region MAE versus client count K at fixed rare-client count" width="100%">
</p>
<p align="center">Synthetic-Skew rare-region MAE rises with <em>K</em> under size-weighted averaging and stays flat under RareFed.</p>

---

## What the theory says

- **FedAvg, one rare client, one local step.** Excess rare-region risk is a factor of <em>K</em> above what the same rare samples support when pooled.
- **RareFed.** In a two-type client family the histogram weights lift every rare-type client strictly above the uniform share 1/<em>K</em>. That is a <em>weight</em> certificate, not a matching rare-region risk rate.
- **SCAFFOLD / FedProx / DRFA / pFedMe** keep sample-size aggregation weights, so they stay label-blind in the sense of the paper.

---

## Quick start

Python 3.9+ and PyTorch 2.0+. CUDA is optional.

```bash
pip install -r requirements.txt
python scripts/smoke_test.py

python rarefed.py --dataset california --method rarefed --K 10 --gamma 0.1
python rarefed.py --dataset california --method fedavg --K 10 --gamma 0.1
python rarefed.py --dataset california --method scaffold --K 10 --gamma 0.1
```

---

## Reproduce the tables

```bash
python run_all.py
python scripts/verify_tables.py
```

Published cells live in [`results/paper_tables.json`](results/paper_tables.json).

| Experiment | What it is |
|---|---|
| Synthetic <em>K</em> sweep | Rare MAE at <em>K</em><sub>rare</sub> = 1, <em>K</em> ∈ {5, 10, 20, 50} |
| Synthetic <em>K</em><sub>rare</sub> sweep | Rare MAE at <em>K</em> = 20, <em>K</em><sub>rare</sub> ∈ {1, 2, 5} |
| Real datasets | California Housing, Abalone, Superconductor, medical expenditure (<em>K</em> = 10, Dirichlet γ = 0.1) |
| <em>E</em> = 1 vs <em>E</em> = 5 | California Housing federated rows |

### Methods

| Flag | Method |
|---|---|
| `fedavg` | FedAvg |
| `fedprox` | FedProx |
| `scaffold` | SCAFFOLD (control variates, sample-size weights) |
| `drfa` | DRFA |
| `pfedme` | pFedMe |
| `feddisco` | FedDisco (discrepancy-aware aggregation) |
| `feddecorr` | FedDecorr (local feature decorrelation; sample-size weights) |
| `rarefed` | RareFed |
| `local` | Local-only |
| `pooled` | Pooled oracle (centralized) |

### Datasets

- **Synthetic-Skew** — generated on the fly. Linear model, Gaussian features, rare region past +2σ<sub>Y</sub>.
- **California Housing** — scikit-learn. Rare region: top 5% of the training split.
- **Abalone** — UCI. Rare region: ages ≥ 15.
- **Superconductor** — UCI. Rare region: temperatures > 100 K.
- **Medical expenditure** — Deb and Trivedi (1997) / Ecdat MedExp. Rare region: top 5% of training expenditure. Index columns are dropped (14 features).

All methods use a 3-layer MLP (128–64–32, ReLU) and SGD. Rare/common groups are split separately so a singleton rare point stays in train.

---

## Layout

```
rarefed.py                 trainer and methods
run_all.py                 campaign runner
scripts/smoke_test.py      local smoke
scripts/weight_audit.py    rare-share / client-weight audit (no training)
scripts/verify_tables.py
results/paper_tables.json
supplement/supplementary material.pdf    optional proofs and bookkeeping
figures/                   Fig.1 motivation (v3) and Fig.2 pipeline used above
```
