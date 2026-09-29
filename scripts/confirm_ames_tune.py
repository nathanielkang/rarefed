"""5-seed confirm for Ames RareFed lr=1e-2 candidates from probe_s0."""
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import tune_rarefed_h8_ames as t  # noqa: E402

REF = {"scaffold": 0.9457, "drfa": 0.9917, "fedavg": 1.0269}
CONFIGS = [(40, 1e-2), (20, 1e-2), (10, 1e-2)]
SEEDS = [0, 1, 2, 3, 4]


def main():
    jobs = [("ames", B, lr, 5, s, 100) for B, lr in CONFIGS for s in SEEDS]
    print(f"confirm jobs={len(jobs)}", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(t.run_one, *j) for j in jobs]
        for fut in as_completed(futs):
            ds, tag, seed, rare, status, dt = fut.result()
            rare_s = f"{rare:.4f}" if rare is not None else "nan"
            print(f"{status:4s} {tag} s{seed} rare={rare_s} {dt:.1f}s", flush=True)

    print("\n=== Ames 5-seed confirm ===", flush=True)
    for B, lr in CONFIGS:
        vals = []
        for s in SEEDS:
            p = t._dest("ames", t._tag(B, lr, 5), s)
            if not p.exists():
                continue
            o = json.loads(p.read_text(encoding="utf-8"))
            r = o.get("rare_mae")
            if isinstance(r, (int, float)) and math.isfinite(float(r)):
                vals.append(float(r))
        if not vals:
            print(f"B={B} lr={lr:g} NO DATA", flush=True)
            continue
        mu, sd = float(np.mean(vals)), float(np.std(vals))
        pack = dict(REF)
        pack["rarefed"] = mu
        order = sorted(pack.items(), key=lambda kv: kv[1])
        rank = next(i for i, (m, _) in enumerate(order, 1) if m == "rarefed")
        flag = "KEEP" if rank <= 2 else "drop"
        print(
            f"B={B} lr={lr:g}  {mu:.4f}±{sd:.4f} n={len(vals)}  "
            f"rank={rank} {flag}  order={order}",
            flush=True,
        )


if __name__ == "__main__":
    main()
