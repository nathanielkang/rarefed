"""Where the aggregation weight goes on the real Dirichlet partitions.

Rebuilds the train split and the K=10, gamma=0.1 partition of run_experiment
for seeds 0-4 and reports, without training:
  rare_share   weight-averaged rare fraction sum_k w_k rho_k
  top_weight   weight on the fewest clients holding 90% of rare training points
under sample-size (FedAvg), FedDisco, and RareFed weights, RareFed with
B in {10, 20, 40}, and RareFed on Laplace-noised histograms.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import rel_entr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rarefed  # noqa: E402

DATASETS = [d for d in sys.argv[1:]] or ["california", "abalone", "superconductor", "medexp"]
SEEDS = [0, 1, 2, 3, 4]
K, GAMMA = 10, 0.1
EPS = [1.0, 0.1]
DRAWS = 50
OUT = ROOT / "results" / "weight_audit.json"


def client_labels(name, seed):
    X, y, threshold = rarefed.load_dataset(name)
    if threshold is None and name in rarefed._EXTRA_DATASETS:
        k = max(10, int(round(0.05 * len(y))))
        kth = float(np.partition(y, len(y) - k)[len(y) - k])
        threshold = float(np.nextafter(np.float32(kth), np.float32(-np.inf)))
    split_cut = threshold if threshold is not None else float(np.percentile(y, 95))
    _, _, y_tr, y_te = rarefed.rare_aware_split(X, y, test_size=0.2, seed=seed, threshold=split_cut)
    if threshold is None:
        threshold = float(np.percentile(y_tr, 95))
        if int((y_te > threshold).sum()) < 5:
            threshold = split_cut
    idx = rarefed.dirichlet_partition(y_tr, K, GAMMA, seed=seed)
    return [y_tr[np.asarray(i, dtype=int)] for i in idx], float(threshold)


def kl_weights_from_hists(hists, n_clients, delta):
    pi = np.asarray(n_clients, float) / np.sum(n_clients)
    p_hats = [h / h.sum() if h.sum() > 0 else np.ones_like(h) / len(h) for h in hists]
    p_bar = np.maximum(sum(p * q for p, q in zip(pi, p_hats)), 1e-12)
    d = [max(np.sum(rel_entr(np.maximum(p, 1e-12), p_bar)), delta) for p in p_hats]
    raw = np.asarray(n_clients, float) * np.asarray(d)
    return raw / raw.sum()


def summarize(w, rho, top):
    w = np.asarray(w, float)
    return float(np.dot(w, rho)), float(w[top].sum())


def main():
    rng = np.random.default_rng(12345)
    report, examples = {}, {}
    for name in DATASETS:
        rows = []
        for seed in SEEDS:
            ys, cut = client_labels(name, seed)
            n_k = np.array([len(y) for y in ys], float)
            rare_k = np.array([(y > cut).sum() for y in ys], float)
            rho = np.divide(rare_k, n_k, out=np.zeros_like(rare_k), where=n_k > 0)
            order = np.argsort(-rare_k)
            covered = np.cumsum(rare_k[order]) / rare_k.sum()
            m = int(np.searchsorted(covered, 0.9) + 1)
            top = order[:m]
            ys_nonempty = [y if len(y) else np.array([np.nan]) for y in ys]
            keep = n_k > 0
            live = [y for y, k in zip(ys, keep) if k]

            def expand(wlive):
                w = np.zeros(K)
                w[keep] = wlive
                return w

            pi = n_k / n_k.sum()
            row = {"seed": seed, "m90": m, "rare_frac": float(rare_k.sum() / n_k.sum())}
            row["fedavg"] = summarize(pi, rho, top)
            row["feddisco"] = summarize(expand(rarefed.compute_disco_weights(live)), rho, top)
            for B in (10, 20, 40):
                row[f"rarefed_B{B}"] = summarize(expand(rarefed.compute_kl_weights(live, n_bins=B)), rho, top)
            all_y = np.concatenate(live)
            bins = np.linspace(all_y.min() - 1e-6, all_y.max() + 1e-6, 21)
            hists = [np.histogram(y, bins=bins)[0].astype(float) for y in live]
            n_live = [len(y) for y in live]
            for eps in EPS:
                vals = []
                for _ in range(DRAWS):
                    noisy = [np.maximum(h + rng.laplace(0.0, 1.0 / eps, size=h.shape), 0.0) for h in hists]
                    vals.append(summarize(expand(kl_weights_from_hists(noisy, n_live, 1.0 / sum(n_live))), rho, top))
                row[f"rarefed_eps{eps}"] = tuple(np.mean(vals, axis=0).tolist())
            if seed == 0:
                examples[name] = {"n_k": n_k.tolist(), "rare_k": rare_k.tolist(), "pi": pi.tolist(),
                                  "alpha": expand(rarefed.compute_kl_weights(live)).tolist(),
                                  "disco": expand(rarefed.compute_disco_weights(live)).tolist()}
            rows.append(row)
            print(name, seed, json.dumps(row), flush=True)
        report[name] = rows
    report["examples_seed0"] = examples
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    keys = ["fedavg", "feddisco", "rarefed_B10", "rarefed_B20", "rarefed_B40", "rarefed_eps1.0", "rarefed_eps0.1"]
    print("\nmean over seeds: rare_share / top_weight ; m90")
    for name in DATASETS:
        rows = report[name]
        m90 = np.mean([r["m90"] for r in rows])
        parts = []
        for k in keys:
            arr = np.array([r[k] for r in rows])
            mu, sd = arr.mean(axis=0), arr.std(axis=0)
            parts.append(f"{k}={mu[0]:.3f}+-{sd[0]:.3f}/{mu[1]:.3f}+-{sd[1]:.3f}")
        print(name, f"m90={m90:.1f}", " ".join(parts), flush=True)


if __name__ == "__main__":
    main()
