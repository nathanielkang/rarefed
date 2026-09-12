"""Smoke test for RareFed: rare-aware split + one-round synthetic run."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rarefed import generate_synthetic, rare_aware_split, run_experiment, write_json_atomic


def test_singleton_rare_stays_in_train():
    rng = np.random.RandomState(0)
    X = rng.randn(30, 3).astype(np.float32)
    y = rng.randn(30).astype(np.float32)
    y[-1] = y.max() + 10.0
    threshold = float(y[-1] - 1.0)
    Xtr, Xte, ytr, yte = rare_aware_split(
        X, y, test_size=0.2, seed=0, threshold=threshold
    )
    assert (ytr > threshold).sum() >= 1, "rare group dropped from train"
    print("PASS singleton rare stays in train")


def test_synthetic_one_round(method):
    cfg = {
        "dataset": "synthetic",
        "method": method,
        "seed": 0,
        "K": 4,
        "K_rare": 1,
        "gamma": 0.1,
        "T": 1,
        "E": 1,
        "lr": 1e-3,
        "batch_size": 32,
        "B": 10,
        "n_total": 400,
        "fedprox_mu": 0.01,
        "delta": 1e-3,
    }
    out = run_experiment(cfg)
    assert "rare_mae" in out and "overall_mae" in out
    assert np.isfinite(out["overall_mae"])
    print(f"PASS {method} one-round synthetic: overall_mae={out['overall_mae']:.3f}")
    return out


def test_atomic_write(tmp_path):
    payload = {"method": "rarefed", "overall_mae_mean": 1.0, "per_seed": [{"rare_mae": 1.2}]}
    dest = tmp_path / "capsule.json"
    write_json_atomic(dest, payload)
    assert dest.exists() and dest.stat().st_size > 0
    print("PASS atomic JSON write")


if __name__ == "__main__":
    test_singleton_rare_stays_in_train()
    test_synthetic_one_round("rarefed")
    test_synthetic_one_round("scaffold")
    test_atomic_write(ROOT / "results" / "_smoke")
    print("ALL SMOKE CHECKS PASSED")
