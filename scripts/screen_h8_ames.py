"""Paper-protocol screen for DELVE house-price-8H and Ames.

K=10, Dirichlet gamma=0.1, E=5, B=20, lr=1e-3, batch_size=64.
Default T=100, seeds 0..4. Federated methods only.
Rare cut matches California: top 5% of the training split.
Targets are price / 1e5 (California Housing units). y is not standardized.

One JSON per (dataset, method, seed, T) under results/screen_h8_ames/.
Existing finite files are skipped, so a killed run can be resumed.
"""
import argparse
import math
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "screen_h8_ames"
DATASETS = ["house8h", "ames"]
METHODS = [
    "fedavg", "fedprox", "scaffold", "drfa", "pfedme",
    "feddisco", "feddecorr", "rarefed",
]


def _dest(dataset, method, seed, rounds):
    return OUT / f"{dataset}_{method}_s{seed}_T{rounds}.json"


def _finite_rare(path):
    if not path.exists():
        return False
    import json
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    rare = obj.get("rare_mae")
    return isinstance(rare, (int, float)) and math.isfinite(float(rare))


def run_one(dataset, method, seed, rounds):
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    import torch
    torch.set_num_threads(2)
    import rarefed

    dest = _dest(dataset, method, seed, rounds)
    if _finite_rare(dest):
        obj = __import__("json").loads(dest.read_text(encoding="utf-8"))
        return dataset, method, seed, float(obj["rare_mae"]), "skip", 0.0

    cfg = {
        "dataset": dataset,
        "method": method,
        "K": 10,
        "K_rare": 1,
        "gamma": 0.1,
        "T": rounds,
        "E": 5,
        "lr": 1e-3,
        "batch_size": 64,
        "B": 20,
        "seed": seed,
        "fedprox_mu": 0.01,
        "drfa_dro_lr": 0.1,
        "pfedme_lambda": 1.0,
        "feddecorr_beta": 0.1,
    }
    t0 = time.time()
    try:
        metrics = rarefed.run_experiment(cfg)
    except Exception:
        err_path = dest.with_suffix(".err.txt")
        err_path.write_text(traceback.format_exc(), encoding="utf-8")
        return dataset, method, seed, None, "fail", time.time() - t0
    rare = metrics.get("rare_mae")
    if rare is None or not math.isfinite(float(rare)):
        return dataset, method, seed, None, "nan", time.time() - t0
    payload = {
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "K": 10,
        "gamma": 0.1,
        "T": rounds,
        "E": 5,
        "B": 20,
        "lr": 1e-3,
        "batch_size": 64,
        "y_unit": "USD/1e5",
        "rare_cut": "top 5 percent of the training split; target not standardized",
        "scaffold": "Option II corr = c_global - c_local",
        "rare_mae": float(rare),
        "overall_mae": float(metrics["overall_mae"]),
        "rare_rmse": float(metrics["rare_rmse"]),
    }
    rarefed.write_json_atomic(dest, payload)
    return dataset, method, seed, float(rare), "ok", time.time() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--T", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [
        (d, m, s, args.T)
        for d in args.datasets
        for m in args.methods
        for s in args.seeds
    ]
    print(f"jobs={len(jobs)} workers={args.workers} T={args.T}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, *job) for job in jobs]
        for fut in as_completed(futures):
            dataset, method, seed, rare, status, elapsed = fut.result()
            if rare is None:
                print(f"{status.upper()} {dataset} {method} s{seed} {elapsed:.1f}s", flush=True)
            else:
                print(
                    f"{status.upper()} {dataset} {method} s{seed} "
                    f"rare={rare:.4f} {elapsed:.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
