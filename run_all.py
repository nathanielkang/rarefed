"""
Reproduce the reported federated runs.

Usage:
    python run_all.py
    python run_all.py --experiment main
    python run_all.py --experiment synthetic
    python run_all.py --experiment ablation
    python run_all.py --experiment gamma
"""

import argparse
import json
import os
import subprocess
import sys
from itertools import product


METHODS = [
    "local", "pooled", "fedavg", "fedprox", "scaffold", "drfa", "pfedme",
    "feddisco", "fedlaw", "fedaware", "feddecorr", "rarefed",
]
PAPER_METHODS = [
    "local", "pooled", "fedavg", "fedprox", "drfa", "pfedme",
    "feddisco", "fedlaw", "fedaware", "rarefed",
]
REAL_DATASETS = ["california", "abalone", "superconductor"]
OUTPUT_DIR = "results"


def run_cmd(args_list):
    cmd = [sys.executable, "rarefed.py"] + [str(a) for a in args_list]
    print(f"\n{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    print(f"{'='*60}")
    subprocess.run(cmd, check=True)


def experiment_main_table():
    """Real-data comparison at K=10 and Dirichlet concentration 0.1."""
    os.makedirs(f"{OUTPUT_DIR}/main", exist_ok=True)
    for ds in REAL_DATASETS:
        for method in METHODS:
            out = f"{OUTPUT_DIR}/main/{ds}_{method}.json"
            extra = []
            if method == "fedprox":
                extra = ["--fedprox_mu", "0.01"]
            elif method == "drfa":
                extra = ["--drfa_dro_lr", "0.1"]
            elif method == "pfedme":
                extra = ["--pfedme_lambda", "1.0"]

            run_cmd([
                "--dataset", ds, "--method", method,
                "--K", 10, "--gamma", 0.1,
                "--T", 100, "--E", 5, "--lr", 1e-3,
                "--batch_size", 64, "--output", out,
            ] + extra)


def experiment_synthetic():
    """Synthetic-Skew at one rare client for K in {5, 10, 20, 50}, plus the wider rare-client grid."""
    os.makedirs(f"{OUTPUT_DIR}/synthetic", exist_ok=True)
    for K in [5, 10, 20, 50]:
        for K_rare in [1, 2, 5]:
            if K_rare > K:
                continue
            methods = PAPER_METHODS if K_rare == 1 else ["fedavg", "rarefed"]
            for method in methods:
                out = f"{OUTPUT_DIR}/synthetic/K{K}_Kr{K_rare}_{method}.json"
                run_cmd([
                    "--dataset", "synthetic", "--method", method,
                    "--K", K, "--K_rare", K_rare,
                    "--T", 100, "--E", 5, "--lr", 1e-3,
                    "--batch_size", 64, "--output", out,
                ])


def experiment_ablation():
    """Ablation on California Housing."""
    os.makedirs(f"{OUTPUT_DIR}/ablation", exist_ok=True)
    for method in ["fedavg", "grad_norm_rw", "loss_rw", "rarefed"]:
        out = f"{OUTPUT_DIR}/ablation/california_{method}.json"
        run_cmd([
            "--dataset", "california", "--method", method,
            "--K", 10, "--gamma", 0.1,
            "--T", 100, "--E", 5, "--lr", 1e-3,
            "--batch_size", 64, "--output", out,
        ])


def experiment_gamma():
    """Heterogeneity sweep on California Housing."""
    os.makedirs(f"{OUTPUT_DIR}/gamma", exist_ok=True)
    for gamma in [0.1, 0.5, 1.0]:
        for method in ["fedavg", "fedprox", "drfa", "pfedme", "rarefed", "pooled"]:
            out = f"{OUTPUT_DIR}/gamma/gamma{gamma}_{method}.json"
            extra = []
            if method == "fedprox":
                extra = ["--fedprox_mu", "0.01"]
            elif method == "drfa":
                extra = ["--drfa_dro_lr", "0.1"]
            elif method == "pfedme":
                extra = ["--pfedme_lambda", "1.0"]

            run_cmd([
                "--dataset", "california", "--method", method,
                "--K", 10, "--gamma", gamma,
                "--T", 100, "--E", 5, "--lr", 1e-3,
                "--batch_size", 64, "--output", out,
            ] + extra)


def experiment_bins():
    """Sensitivity to the number of histogram bins."""
    os.makedirs(f"{OUTPUT_DIR}/bins", exist_ok=True)
    for B in [5, 10, 15, 20, 30, 50, 75, 100]:
        out = f"{OUTPUT_DIR}/bins/B{B}.json"
        run_cmd([
            "--dataset", "california", "--method", "rarefed",
            "--K", 10, "--gamma", 0.1, "--B", B,
            "--T", 100, "--E", 5, "--lr", 1e-3,
            "--batch_size", 64, "--output", out,
        ])


EXPERIMENTS = {
    "main": experiment_main_table,
    "synthetic": experiment_synthetic,
    "ablation": experiment_ablation,
    "gamma": experiment_gamma,
    "bins": experiment_bins,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=str, default="all",
                        choices=list(EXPERIMENTS.keys()) + ["all"])
    args = parser.parse_args()

    if args.experiment == "all":
        for name, fn in EXPERIMENTS.items():
            print(f"\n{'#'*60}")
            print(f"# Experiment: {name}")
            print(f"{'#'*60}")
            fn()
    else:
        EXPERIMENTS[args.experiment]()

    print("\nAll experiments complete. Results in ./results/")


if __name__ == "__main__":
    main()
