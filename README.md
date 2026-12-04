# RareFed

**Federated averaging is blind to rare targets when it weights every client by sample size.**

When the extreme values of a continuous target live on only a few clients, sample-size averaging fixes the rare group's share of every server update at its share of the federation, and no local optimizer change can move it. RareFed adds one pre-training exchange: each client sends a coarse label histogram over shared bins, the server floor-smooths those histograms, and it replaces sample-count weights with mixture-KL weights. Local training is ordinary FedAvg.

<p align="center">
  <img src="figures/Figure_1_rare-target.png" alt="Rare-target dilution: label support of community and specialized clients, FedAvg equal client weights, and RareFed mixture-KL weights" width="100%">
</p>
<p align="center"><em>(a)</em> Only a few clients place label mass on the rare region.&nbsp;&nbsp;<em>(b)</em> FedAvg gives every client weight by sample count, so the rare share of each update stays at <em>K</em><sub>rare</sub>/<em>K</em>.&nbsp;&nbsp;<em>(c)</em> After one histogram exchange, RareFed lifts the rare-carrying clients above 1/<em>K</em>.</p>

<p align="center">
  <img src="figures/Figure_2_rarefed_pipeline7.png" alt="RareFed pipeline: one histogram pass with floor smoothing, mixture, mixture KL and weights, then standard local SGD rounds aggregated with the fixed weights" width="100%">
</p>
<p align="center">One histogram pass computes fixed weights; every training round then aggregates local SGD updates with those weights in place of <em>n<sub>k</sub></em>/<em>n</em>.</p>

---

## Method

Each client <em>k</em> bins its labels into <em>B</em> shared equal-width bins and sends the count vector <em>h<sub>k</sub></em> once. The server forms the floor-smoothed distribution

<p align="center"><em>p̂<sub>k,b</sub></em> = (<em>h<sub>k,b</sub></em> + γ<sub>0</sub>) / (<em>n<sub>k</sub></em> + <em>B</em>γ<sub>0</sub>),</p>

the mixture <em>p̄</em> = Σ<sub><em>k</em></sub> π<sub><em>k</em></sub> <em>p̂<sub>k</sub></em>, and the weights α<sub><em>k</em></sub> ∝ <em>n<sub>k</sub></em> · max(KL(<em>p̂<sub>k</sub></em> ‖ <em>p̄</em>), δ). Defaults: <em>B</em> = 20, γ<sub>0</sub> = 1, δ = 1/<em>n</em>. An optional variant releases Laplace-perturbed counts before smoothing, so the histogram exchange is ε-differentially private per client.

What the analysis shows:

- **Dilution.** Under any count-based, label-blind weighting rule, the rare group's share of each update equals its federation fraction, so its signal shrinks as clients are added.
- **Weight certificate.** In a two-type federation with equal client sizes, mixture-KL weights place every rare-type client strictly above the uniform share 1/<em>K</em> and raise the rare group's update coefficient, with finite-sample concentration around the population weights.

---

## Quick start

Python 3.9+ and PyTorch 2.0+. CUDA is optional.

```bash
pip install -r requirements.txt
python scripts/smoke_test.py

python rarefed.py --dataset california --method rarefed --K 10 --gamma 0.1
python rarefed.py --dataset california --method fedavg  --K 10 --gamma 0.1
```

`--gamma` is the Dirichlet concentration used to partition labels across clients.

---

## Reproduce the tables

```bash
python run_all.py
python scripts/verify_tables.py
```

The reported cells (mean and standard deviation over five seeds) are in [`results/paper_tables.json`](results/paper_tables.json).

| Experiment | Setting |
|---|---|
| Synthetic-Skew scaling | Rare-region MAE at <em>K</em><sub>rare</sub> = 1, <em>K</em> ∈ {5, 10, 20, 50}, 400 records per client |
| Real datasets | California Housing, Abalone, Superconductor; <em>K</em> = 10 clients, Dirichlet concentration 0.1; rare MAE, overall MAE, rare RMSE |

All methods share a 3-layer MLP (128–64–32, ReLU) trained with SGD on squared error for <em>T</em> = 100 rounds, <em>E</em> = 5 local epochs, learning rate 1e-3, and batch size 64.

### Methods

| Flag | Method |
|---|---|
| `fedavg` | FedAvg |
| `fedprox` | FedProx |
| `drfa` | DRFA |
| `pfedme` | pFedMe |
| `feddisco` | FedDisco, discrepancy to a uniform target over the shared bins |
| `fedlaw` | FedLAW, aggregation weights learned on a small server proxy |
| `fedaware` | FedAWARE, weights minimizing the norm of the aggregated update |
| `scaffold` | SCAFFOLD (control variates, sample-size weights) |
| `feddecorr` | FedDecorr (local feature decorrelation, sample-size weights) |
| `rarefed` | RareFed |
| `local` | Local-only |
| `pooled` | Pooled oracle (centralized) |

### Datasets

- **Synthetic-Skew**, generated on the fly: five standard normal features, all-ones coefficient, Gaussian noise; the rare region lies above the training mean plus two standard deviations, and one client holds it.
- **California Housing** (scikit-learn): rare region is the top 5% of training targets.
- **Abalone** (UCI): rare region is ages of 15 rings or more.
- **Superconductor** (UCI): rare region is critical temperatures above 100 K.

Histogram bin edges are equal-width cuts of the observed range of the pooled training targets.

---

## Layout

```
rarefed.py                 trainer, aggregation rules, and baselines
run_all.py                 experiment runner
scripts/smoke_test.py      quick local check
scripts/weight_audit.py    client-weight audit without training
scripts/verify_tables.py   consistency check for results/paper_tables.json
results/paper_tables.json  reported table cells
figures/                   the two figures above
```
