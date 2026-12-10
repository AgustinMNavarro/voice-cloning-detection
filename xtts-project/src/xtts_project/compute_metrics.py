"""Compute detection metrics from a scores file produced by detect_deepfake.py.

Score = P(real) from the detector: higher means "more likely genuine".
- False acceptance (FA): a clone scored >= threshold (accepted as real).
- False rejection (FR): a real clip scored < threshold (rejected as cloned).
- EER: the error rate at the threshold where FAR and FRR are equal.
The same 90 real clips are compared against the clones of each reference duration.

Needs only numpy. Usage (from the project root, any Python with numpy):
    python3 src/xtts_project/compute_metrics.py clean
    python3 src/xtts_project/compute_metrics.py phone
Writes results/metrics_<condition>.csv.
"""
import csv
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
THRESHOLD = 0.5   # authors' default decision threshold
DURATIONS = ["15", "30", "60", "90"]


def eer(bona, spoof):
    """EER and its threshold, scanning every observed score as a candidate threshold."""
    best = None
    for t in np.unique(np.concatenate([bona, spoof])):
        frr, far = np.mean(bona < t), np.mean(spoof >= t)
        if best is None or abs(frr - far) < best[0]:
            best = (abs(frr - far), (frr + far) / 2, t)
    return best[1], best[2]


def block(rows, group_key=None, group_val=None):
    sel = [r for r in rows if group_key is None or r[group_key] == group_val]
    bona = np.array([float(r["p_real"]) for r in sel if r["label"] == "bonafide"])
    out = []
    for d in DURATIONS:
        spoof = np.array([float(r["p_real"]) for r in sel if r["label"] == "spoof" and r["ref_s"] == d])
        if len(bona) == 0 or len(spoof) == 0:
            continue
        e, t = eer(bona, spoof)
        out.append({
            "group": group_key or "all", "value": group_val or "all", "ref_s": d,
            "n_real": len(bona), "n_clone": len(spoof),
            "mean_p_real_real": round(float(bona.mean()), 4),
            "mean_p_real_clone": round(float(spoof.mean()), 4),
            "max_p_real_clone": round(float(spoof.max()), 4),
            "FAR_at_0.5": round(float(np.mean(spoof >= THRESHOLD)), 4),
            "FRR_at_0.5": round(float(np.mean(bona < THRESHOLD)), 4),
            "EER": round(float(e), 4), "EER_threshold": round(float(t), 6),
        })
    return out


def main():
    cond = sys.argv[1] if len(sys.argv) > 1 else "clean"
    src = ROOT / "results" / f"scores_{cond}.csv"
    with open(src, newline="") as fh:
        rows = list(csv.DictReader(fh))
    results = block(rows)
    for key in ["participant", "style"]:
        for v in sorted({r[key] for r in rows}):
            results += block(rows, key, v)
    dst = ROOT / "results" / f"metrics_{cond}.csv"
    with open(dst, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader(); w.writerows(results)
    print(f"Condition: {cond}  ({len(rows)} scored clips)")
    print(f"{'ref':>4} {'FAR@0.5':>8} {'FRR@0.5':>8} {'EER':>7} {'P(real) clones':>15} {'P(real) real':>13}")
    for r in results[:len(DURATIONS)]:
        print(f"{r['ref_s']:>3}s {r['FAR_at_0.5']:8.3f} {r['FRR_at_0.5']:8.3f} {r['EER']:7.3f} "
              f"{r['mean_p_real_clone']:15.4f} {r['mean_p_real_real']:13.4f}")
    print(f"Saved to {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
