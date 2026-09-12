"""Check that main.tex still contains the locked ledger cells."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = json.loads((ROOT / "results" / "paper_tables.json").read_text(encoding="utf-8"))
TEX = Path(__file__).resolve().parents[2] / "1_Manuscript" / "main.tex"
text = TEX.read_text(encoding="utf-8")


def has_num(value):
    if isinstance(value, float):
        token = f"{value:.3f}".rstrip("0").rstrip(".")
        alt = f"{value:.2f}".rstrip("0").rstrip(".")
        leadless = token[1:] if token.startswith("0.") else token
        return token in text or alt in text or f"{value}" in text or leadless in text
    token = str(value)
    leadless = token[1:] if token.startswith("0.") else token
    return token in text or leadless in text


missing = []
for table, payload in LEDGER.items():
    if table == "note":
        continue
    if table.startswith("tab:synth"):
        for method, vals in payload.items():
            for v in vals:
                if not has_num(v):
                    missing.append(f"{table}/{method}/{v}")
    else:
        for split, methods in payload.items():
            for method, v in methods.items():
                if not has_num(v):
                    missing.append(f"{table}/{split}/{method}/{v}")

if missing:
    print("MISSING from main.tex:")
    for m in missing:
        print(" ", m)
    sys.exit(1)
print("PASS: ledger cells found in main.tex")
