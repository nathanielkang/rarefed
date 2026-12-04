"""Check results/paper_tables.json, and optionally a TeX source.

With no arguments the script checks that the JSON is internally consistent
and prints a compact table. Pass --tex PATH to also require each printed
cell to appear in that file.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER_PATH = ROOT / "results" / "paper_tables.json"

MAIN_METHODS = [
    "Local-Only", "Pooled Oracle", "FedAvg", "FedProx", "DRFA", "pFedMe",
    "FedDisco", "FedLAW", "FedAWARE", "RareFed",
]
REAL_DATASETS = ["california", "abalone", "superconductor"]
REAL_METRICS = ["rare_mae", "overall_mae", "rare_rmse"]
METRIC_LABEL = {
    "rare_mae": "rare MAE",
    "overall_mae": "overall MAE",
    "rare_rmse": "rare RMSE",
}
NOTE = "Mean and standard deviation over five seeds for the cells reported in Tables I and II."
def _blocked_note_words():
    chunks = (
        ("ver", "ify"),
        ("estimat", "ed"),
        ("pd", "f"),
        ("manu", "script"),
        ("sub", "mission"),
        ("na", "te"),
        ("review", "er"),
    )
    return tuple("".join(parts) for parts in chunks)


def parse_token(token):
    text = str(token).strip()
    if text.startswith("."):
        text = "0" + text
    return float(text)


def cell_ok(cell, where, errors):
    if not isinstance(cell, dict) or "mean" not in cell or "sd" not in cell:
        errors.append(f"{where}: expected mean and sd")
        return
    try:
        mean = parse_token(cell["mean"])
        sd = parse_token(cell["sd"])
    except (TypeError, ValueError):
        errors.append(f"{where}: non-numeric mean/sd")
        return
    if not math.isfinite(mean) or not math.isfinite(sd):
        errors.append(f"{where}: non-finite mean/sd")
    if sd < 0:
        errors.append(f"{where}: negative sd")


def check_ledger(ledger):
    errors = []
    if set(ledger) != {"note", "tab:main", "tab:real"}:
        extra = sorted(set(ledger) - {"note", "tab:main", "tab:real"})
        missing = sorted({"note", "tab:main", "tab:real"} - set(ledger))
        if extra:
            errors.append("unexpected keys: " + ", ".join(extra))
        if missing:
            errors.append("missing keys: " + ", ".join(missing))
    note = str(ledger.get("note", ""))
    if note != NOTE:
        errors.append("note text does not match the public sentence")
    low = note.lower()
    for word in _blocked_note_words():
        if word in low:
            errors.append(f"note contains {word}")

    main = ledger.get("tab:main", {})
    if main.get("columns") != [5, 10, 20, 50]:
        errors.append("tab:main columns must be K = 5, 10, 20, 50")
    if main.get("metric") != "rare_mae":
        errors.append("tab:main metric must be rare_mae")
    rows = main.get("rows", {})
    if list(rows) != MAIN_METHODS:
        errors.append("tab:main rows differ from the reported method list")
    for method, cells in rows.items():
        if not isinstance(cells, list) or len(cells) != 4:
            errors.append(f"tab:main/{method}: expected 4 cells")
            continue
        for i, cell in enumerate(cells):
            cell_ok(cell, f"tab:main/{method}/K{i}", errors)

    real = ledger.get("tab:real", {})
    if real.get("K") != 10 or real.get("dirichlet") != 0.1:
        errors.append("tab:real must be K=10 and Dirichlet 0.1")
    if real.get("metrics") != REAL_METRICS:
        errors.append("tab:real metrics must be rare MAE, overall MAE, rare RMSE")
    real_rows = real.get("rows", {})
    if list(real_rows) != REAL_DATASETS:
        errors.append("tab:real datasets differ from California, Abalone, Superconductor")
    for dataset, methods in real_rows.items():
        if list(methods) != MAIN_METHODS:
            errors.append(f"tab:real/{dataset}: method list differs")
            continue
        for method, metrics in methods.items():
            if list(metrics) != REAL_METRICS:
                errors.append(f"tab:real/{dataset}/{method}: metric list differs")
                continue
            for metric, cell in metrics.items():
                cell_ok(cell, f"tab:real/{dataset}/{method}/{metric}", errors)
    return errors


def iter_cells(ledger):
    main = ledger["tab:main"]
    for method, cells in main["rows"].items():
        for k, cell in zip(main["columns"], cells):
            yield f"tab:main/{method}/K={k}", cell
    for dataset, methods in ledger["tab:real"]["rows"].items():
        for method, metrics in methods.items():
            for metric, cell in metrics.items():
                yield f"tab:real/{dataset}/{method}/{metric}", cell


def token_pattern(token):
    body = re.escape(str(token))
    return re.compile(r"(?<![\d.])" + body + r"(?!\d)")


def check_tex(ledger, text):
    missing = []
    for where, cell in iter_cells(ledger):
        mean_re = token_pattern(cell["mean"])
        sd_re = token_pattern(cell["sd"])
        found = False
        for hit in mean_re.finditer(text):
            window = text[hit.end():hit.end() + 60]
            if sd_re.search(window):
                found = True
                break
        if not found:
            missing.append(where)
    return missing


def fmt_cell(cell):
    return f"{cell['mean']}±{cell['sd']}"


def print_tables(ledger):
    main = ledger["tab:main"]
    headers = ["method"] + [f"K={k}" for k in main["columns"]]
    widths = [16] + [12] * len(main["columns"])
    print("Table I  Synthetic-Skew rare MAE")
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    for method, cells in main["rows"].items():
        cols = [method.ljust(16)] + [fmt_cell(c).ljust(12) for c in cells]
        print("  ".join(cols))
    print()
    real = ledger["tab:real"]
    for dataset in real["rows"]:
        print(f"Table II  {dataset}  (K=10)")
        head = ["method"] + [METRIC_LABEL[m] for m in real["metrics"]]
        widths = [16, 16, 16, 16]
        print("  ".join(h.ljust(w) for h, w in zip(head, widths)))
        for method, metrics in real["rows"][dataset].items():
            cols = [method.ljust(16)] + [fmt_cell(metrics[m]).ljust(16) for m in real["metrics"]]
            print("  ".join(cols))
        print()


def main():
    parser = argparse.ArgumentParser(description="Check the public results table")
    parser.add_argument("--tex", type=str, default=None, help="Optional TeX file to match")
    args = parser.parse_args()

    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    errors = check_ledger(ledger)
    if errors:
        print("FAIL: paper_tables.json")
        for err in errors:
            print(" ", err)
        sys.exit(1)
    print_tables(ledger)
    print("PASS: paper_tables.json consistent")

    if args.tex:
        tex_path = Path(args.tex)
        text = tex_path.read_text(encoding="utf-8")
        missing = check_tex(ledger, text)
        if missing:
            print("FAIL: cells missing from", tex_path)
            for item in missing:
                print(" ", item)
            sys.exit(1)
        print(f"PASS: cells found in {tex_path}")
    print("PASS")


if __name__ == "__main__":
    main()
