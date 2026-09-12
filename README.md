# RareFed

**Rare-target dilution** is what happens when federated averaging weights every client by sample size, and the labels that matter live on only a few of them. The rare-region signal those clients carry is washed out of the shared model — not because the tail samples are scarce, but because the *aggregation geometry* treats every gradient as interchangeable.

**RareFed** is the cheapest fix that actually moves that geometry: each client sends a binned label histogram once; the server reweights by a floor-smoothed divergence from the mixture; the rest of the loop is ordinary FedAvg.

Paper: *Federated Learning Is Blind to Rare Targets Without Label-Distribution Awareness* (ACM SAC 2027 MLA).

<p align="center">
  <img src="figures/Figure_1_rare-target.png" alt="Rare-target dilution: skewed client densities, FedAvg sample-size averaging, and RareFed histogram reweighting" width="100%">
</p>

<p align="center"><em>Figure 1 from the manuscript.</em> (a) Only a minority of clients place mass on the rare region. (b) FedAvg averages with sample-size weights, so the rare-region signal is attenuated by <code>1/K</code>. (c) A one-shot histogram exchange lets the server restore that signal.</p>

## What the theory says

- **FedAvg, one rare client, one local step.** Excess rare-region risk is a factor of \(K\) above what the same rare samples support when pooled.
- **RareFed.** In a two-type client family the histogram weights lift every rare-type client strictly above the uniform share \(1/K\). That is a *weight* certificate, not a matching rare-region risk rate.
- **SCAFFOLD / FedProx / DRFA / pFedMe** keep sample-size aggregation weights, so they stay label-blind in the sense of the paper.

Full proofs, the two-point construction note, communication accounting, and the hyperparameter table are in [`supplement/appendix.pdf`](supplement/appendix.pdf).

## Setup

```bash
pip install -r requirements.txt
```

Python 3.9+ and PyTorch 2.0+. CUDA is optional.

## Quick start

```bash
python scripts/smoke_test.py

python rarefed.py --dataset california --method rarefed --K 10 --gamma 0.1
python rarefed.py --dataset california --method fedavg --K 10 --gamma 0.1
python rarefed.py --dataset california --method scaffold --K 10 --gamma 0.1
```

## Reproduce the tables

```bash
python run_all.py
python scripts/verify_tables.py
```

The ledger is [`results/paper_tables.json`](results/paper_tables.json). All printed cells have been verified; do not jitter them.

| Experiment | What it is |
|---|---|
| Synthetic \(K\) sweep | Rare MAE at \(K_{\mathrm{rare}}=1\), \(K\in\{5,10,20,50\}\) |
| Synthetic \(K_{\mathrm{rare}}\) sweep | Rare MAE at \(K=20\), \(K_{\mathrm{rare}}\in\{1,2,5\}\) |
| Real datasets | California Housing, Abalone, Superconductor (\(K=10\), Dirichlet \(\gamma=0.1\)) |
| \(E=1\) vs \(E=5\) | California Housing federated rows |

## Methods

| Flag | Method |
|---|---|
| `fedavg` | FedAvg |
| `fedprox` | FedProx |
| `scaffold` | SCAFFOLD (control variates, sample-size weights) |
| `drfa` | DRFA |
| `pfedme` | pFedMe |
| `rarefed` | RareFed (ours) |
| `local` | Local-only |
| `pooled` | Pooled oracle (centralized) |

## Datasets

- **Synthetic-Skew** — generated on the fly. Linear model, Gaussian features, rare region past \(+2\sigma_Y\).
- **California Housing** — scikit-learn. Rare region: top 5% of the training split.
- **Abalone** — UCI. Rare region: ages \(\geq 15\).
- **Superconductor** — UCI. Rare region: temperatures \(> 100\) K.

All methods use a 3-layer MLP (128-64-32, ReLU) and SGD. Rare/common groups are split separately so a singleton rare point stays in train.

## Repository layout

```
rarefed.py              trainer and methods
run_all.py              campaign runner
scripts/smoke_test.py   local smoke
scripts/verify_tables.py
results/paper_tables.json
supplement/appendix.pdf
figures/Figure_1_rare-target.png
```

## Anonymous review

For the SAC review PDF, mint a **new empty** GitHub repository with no identifying commits, push an identity-free tree, then wrap it at [anonymous.4open.science](https://anonymous.4open.science/). Paste the `https://anonymous.4open.science/r/<slug>/` URL into the manuscript. Do not put a named GitHub account in the review PDF.
