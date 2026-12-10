"""False acceptances and false rejections at a range of decision thresholds.

Shows the trade-off between the two errors with the project's own data: raising the
threshold rejects more clones but also more real voices, and vice versa.
Needs only numpy. Usage: python3 src/xtts_project/threshold_sweep.py
Writes results/threshold_sweep.csv (all clones pooled, every condition).
"""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS = [0.0001, 0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999]

out = []
for cond in ["clean", "phone", "voip"]:
    f = ROOT / "results" / f"scores_{cond}.csv"
    if not f.exists():
        continue
    rows = list(csv.DictReader(open(f, newline="")))
    real = np.array([float(r["p_real"]) for r in rows if r["label"] == "bonafide"])
    clone = np.array([float(r["p_real"]) for r in rows if r["label"] == "spoof"])
    for t in THRESHOLDS:
        out.append({"condition": cond, "threshold": t,
                    "false_acceptances": int((clone >= t).sum()), "n_clones": len(clone),
                    "FAR": round(float(np.mean(clone >= t)), 4),
                    "false_rejections": int((real < t).sum()), "n_real": len(real),
                    "FRR": round(float(np.mean(real < t)), 4)})
dst = ROOT / "results" / "threshold_sweep.csv"
with open(dst, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for r in out:
    print(f"{r['condition']:6s} t={r['threshold']:<7} FA {r['false_acceptances']:3d}/{r['n_clones']}  "
          f"FR {r['false_rejections']:2d}/{r['n_real']}")
print(f"Saved to {dst.relative_to(ROOT)}")
