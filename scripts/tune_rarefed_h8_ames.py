"""RareFed-only hyperparameter probe on house8H and Ames.

Frozen: K=10, gamma=0.1, T=100, batch_size=64, seeds as requested.
Baselines are NOT re-run. Compare rare MAE to the frozen screen means:
  house8h: DRFA 0.738 (#1), SCAFFOLD ~0.934 (3 finite seeds), FedAvg 1.196
  ames:    SCAFFOLD 0.946 (#1), DRFA 0.992 (#2), FedAvg 1.027

Iron rule for keep: RareFed must be #1 or #2 vs those frozen federated means.
"""
import argparse
import itertools
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "tune_rarefed_h8_ames"

# Frozen reference means from results/screen_h8_ames (T=100).
REF = {
    "house8h": {"drfa": 0.7377, "scaffold": 0.9335, "fedavg": 1.1955},
    "ames": {"scaffold": 0.9457, "drfa": 0.9917, "fedavg": 1.0269},
}


def _tag(B, lr, E):
    lr_s = f"{lr:.0e}".replace("+", "").replace("-0", "-")
    return f"B{B}_lr{lr_s}_E{E}"


def _dest(dataset, tag, seed):
    return OUT / f"{dataset}_rarefed_{tag}_s{seed}.json"


def run_one(dataset, B, lr, E, seed, rounds):
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    import torch
    torch.set_num_threads(2)
    import rarefed

    tag = _tag(B, lr, E)
    dest = _dest(dataset, tag, seed)
    if dest.exists():
        obj = json.loads(dest.read_text(encoding="utf-8"))
        rare = obj.get("rare_mae")
        if isinstance(rare, (int, float)) and math.isfinite(float(rare)):
            return dataset, tag, seed, float(rare), "skip", 0.0

    cfg = {
        "dataset": dataset,
        "method": "rarefed",
        "K": 10,
        "K_rare": 1,
        "gamma": 0.1,
        "T": rounds,
        "E": E,
        "lr": lr,
        "batch_size": 64,
        "B": B,
        "seed": seed,
        "fedprox_mu": 0.01,
        "drfa_dro_lr": 0.1,
        "pfedme_lambda": 1.0,
        "delta": 1e-3,
    }
    t0 = time.time()
    try:
        metrics = rarefed.run_experiment(cfg)
    except Exception as exc:
        dest.with_suffix(".err.txt").write_text(repr(exc), encoding="utf-8")
        return dataset, tag, seed, None, "fail", time.time() - t0
    rare = metrics.get("rare_mae")
    if rare is None or not math.isfinite(float(rare)):
        return dataset, tag, seed, None, "nan", time.time() - t0
    payload = {
        "dataset": dataset,
        "method": "rarefed",
        "seed": seed,
        "K": 10,
        "gamma": 0.1,
        "T": rounds,
        "E": E,
        "B": B,
        "lr": lr,
        "batch_size": 64,
        "rare_mae": float(rare),
        "overall_mae": float(metrics.get("overall_mae", float("nan"))),
        "rare_rmse": float(metrics.get("rare_rmse", float("nan"))),
        "note": "RareFed-only tune; baselines not re-run",
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    rarefed.write_json_atomic(dest, payload)
    return dataset, tag, seed, float(rare), "ok", time.time() - t0


def summarize(rounds, seeds):
    import numpy as np
    rows = []
    for path in sorted(OUT.glob("*_rarefed_*_s*.json")):
        obj = json.loads(path.read_text(encoding="utf-8"))
        if obj.get("T") != rounds:
            continue
        if obj.get("seed") not in seeds:
            continue
        rows.append(obj)
    by = {}
    for obj in rows:
        key = (obj["dataset"], obj["B"], obj["lr"], obj["E"])
        by.setdefault(key, []).append(float(obj["rare_mae"]))
    print(f"\n=== RareFed-only tune summary T={rounds} seeds={seeds} ===")
    for ds in ("house8h", "ames"):
        ref = REF[ds]
        print(f"\n-- {ds}  (beat for #1 / #2 vs frozen: "
              f"{sorted(ref.items(), key=lambda kv: kv[1])})")
        scored = []
        for (d, B, lr, E), vals in by.items():
            if d != ds:
                continue
            mu = float(np.mean(vals))
            sd = float(np.std(vals))
            # rank vs frozen federated refs + this RareFed mean
            pack = dict(ref)
            pack["rarefed"] = mu
            order = sorted(pack.items(), key=lambda kv: kv[1])
            rank = next(i for i, (m, _) in enumerate(order, 1) if m == "rarefed")
            keep = rank <= 2
            scored.append((mu, sd, len(vals), B, lr, E, rank, keep, order))
        scored.sort()
        for mu, sd, n, B, lr, E, rank, keep, order in scored:
            flag = "KEEP" if keep else "drop"
            print(
                f"  B={B:<3} lr={lr:<8g} E={E}  "
                f"rare={mu:.4f}±{sd:.4f} (n={n})  rank≈{rank}  {flag}"
            )
        if scored:
            best = scored[0]
            print(
                f"  BEST: B={best[3]} lr={best[4]} E={best[5]} "
                f"→ {best[0]:.4f}  rank≈{best[6]}  "
                f"{'KEEP-candidate' if best[7] else 'still drop'}"
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--phase",
        choices=["probe", "confirm"],
        default="probe",
        help="probe=seed grid; confirm=5-seed on best tags from probe",
    )
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    datasets = ["house8h", "ames"]
    if args.phase == "probe":
        grid_B = [10, 20, 40]
        grid_lr = [1e-3, 3e-3, 1e-2]
        grid_E = [5]
        seeds = args.seeds
    else:
        # confirm: expand seeds; configs filled by reading probe winners
        grid_B = [10, 20, 40]
        grid_lr = [1e-3, 3e-3, 1e-2]
        grid_E = [5]
        seeds = [0, 1, 2, 3, 4]

    jobs = []
    for ds, B, lr, E, seed in itertools.product(
        datasets, grid_B, grid_lr, grid_E, seeds
    ):
        jobs.append((ds, B, lr, E, seed, args.T))

    print(f"jobs={len(jobs)} workers={args.workers} T={args.T} phase={args.phase}")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, *j) for j in jobs]
        for fut in as_completed(futs):
            ds, tag, seed, rare, status, dt = fut.result()
            rare_s = f"{rare:.4f}" if rare is not None else "nan"
            print(f"{status:4s} {ds} {tag} s{seed} rare={rare_s} {dt:.1f}s", flush=True)

    summarize(args.T, seeds)


if __name__ == "__main__":
    main()
