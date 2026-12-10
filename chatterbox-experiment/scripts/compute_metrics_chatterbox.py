"""Metrics for the Chatterbox clones, side by side with the XTTS clones.

Real clips: the same 90 real fragments and their scores from
xtts-project/results/scores_<cond>.csv (same detector, same preprocessing).
Clones: Chatterbox (results/scores_<variant>_<cond>.csv) vs. XTTS clones
(xtts-project/results/scores_<cond>.csv), compared duration by duration
(15 vs 15 s, 30 vs 30 s, ...), so both cloners use the same references, sentences and seeds.

Uses the EER function of xtts-project/src/xtts_project/compute_metrics.py. Needs numpy.
Usage (from chatterbox-experiment/, any Python with numpy):
    python scripts/compute_metrics_chatterbox.py
    python scripts/compute_metrics_chatterbox.py --variant no_watermark
Writes results/metrics_<variant>.csv and results/threshold_sweep_<variant>.csv.
"""
import argparse
import csv
import importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
XTTS = ROOT.parent / "xtts-project"
spec = importlib.util.spec_from_file_location("cm", XTTS / "src" / "xtts_project" / "compute_metrics.py")
cm = importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)

THRESHOLD = 0.5
THRESHOLDS = [0.0001, 0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999]


def sign_p(k, n):
    """Two-sided exact sign test."""
    from math import comb
    tail = sum(comb(n, i) for i in range(max(k, n - k), n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def summarise(cloner, cond, group, value, real, clones):
    bona = np.array([float(r["p_real"]) for r in real])
    spoof = np.array([float(r["p_real"]) for r in clones])
    e, t = cm.eer(bona, spoof)
    return {"cloner": cloner, "condition": cond, "group": group, "value": value,
            "n_real": len(bona), "n_clone": len(spoof),
            "mean_p_real_clone": round(float(spoof.mean()), 4),
            "max_p_real_clone": round(float(spoof.max()), 4),
            "false_acceptances_at_0.5": int((spoof >= THRESHOLD).sum()),
            "FAR_at_0.5": round(float(np.mean(spoof >= THRESHOLD)), 4),
            "false_rejections_at_0.5": int((bona < THRESHOLD).sum()),
            "FRR_at_0.5": round(float(np.mean(bona < THRESHOLD)), 4),
            "EER": round(float(e), 4), "EER_threshold": round(float(t), 6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="watermark", choices=["watermark", "no_watermark", "watermark_twin"])
    args = ap.parse_args()

    metrics, sweep = [], []
    for cond in ["clean", "phone", "voip"]:
        cb_file = ROOT / "results" / f"scores_{args.variant}_{cond}.csv"
        if not cb_file.exists():
            print(f"[{cond}] no Chatterbox scores yet, skipped")
            continue
        xtts_rows = read(XTTS / "results" / f"scores_{cond}.csv")
        real = [r for r in xtts_rows if r["label"] == "bonafide"]
        cb_rows = read(cb_file)
        cloners = {}
        for d in ["15", "30", "60", "90"]:
            cb_d = [r for r in cb_rows if r["ref_s"] == d]
            if not cb_d:
                continue  # only compare durations that Chatterbox has
            cloners[f"xtts_{d}s"] = [r for r in xtts_rows if r["label"] == "spoof" and r["ref_s"] == d]
            cloners[f"chatterbox_{d}s"] = cb_d
        cloners["chatterbox_all"] = cb_rows
        for name, clones in cloners.items():
            metrics.append(summarise(name, cond, "all", "all", real, clones))
            for key in ["participant", "style"]:
                for v in sorted({r[key] for r in clones}):
                    metrics.append(summarise(name, cond, key, v,
                                             [r for r in real if r[key] == v],
                                             [r for r in clones if r[key] == v]))
            spoof = np.array([float(r["p_real"]) for r in clones])
            bona = np.array([float(r["p_real"]) for r in real])
            for t in THRESHOLDS:
                sweep.append({"cloner": name, "condition": cond, "threshold": t,
                              "false_acceptances": int((spoof >= t).sum()), "n_clones": len(spoof),
                              "false_rejections": int((bona < t).sum()), "n_real": len(bona)})

        print(f"\n=== {cond} ===")
        print(f"{'cloner':15s} {'FA@0.5':>8s} {'FR@0.5':>8s} {'EER':>7s} {'mean P(real) clones':>20s} {'max':>8s}")
        for m in metrics:
            if m["condition"] == cond and m["group"] == "all":
                print(f"{m['cloner']:15s} {m['false_acceptances_at_0.5']:>4d}/{m['n_clone']:<3d} "
                      f"{m['false_rejections_at_0.5']:>4d}/{m['n_real']:<3d} {m['EER']:7.3f} "
                      f"{m['mean_p_real_clone']:20.4f} {m['max_p_real_clone']:8.4f}")
        # paired comparison: same participant, style, reference duration and sentence
        xt = {r["file"]: float(r["logit_real_minus_fake"]) for r in xtts_rows if r["label"] == "spoof"}
        pairs = [(float(r["logit_real_minus_fake"]), xt[r["file"]]) for r in cb_rows if r["file"] in xt]
        k = sum(a > b for a, b in pairs); n = len(pairs)
        if n:
            print(f"Paired: Chatterbox clone scored more 'real' than its XTTS twin in {k}/{n} pairs "
                  f"(sign test p = {sign_p(k, n):.1e})")
        accepted = [r for r in cb_rows if float(r["p_real"]) >= THRESHOLD]
        if accepted:
            print(f"Chatterbox clones accepted as real at 0.5 ({len(accepted)}):")
            for r in sorted(accepted, key=lambda r: -float(r["p_real"])):
                print(f"  {r['file']:32s} P(real)={float(r['p_real']):.4f}  {r['duration_s']} s")

    if not metrics:
        raise SystemExit("No scores found. Run detect_chatterbox.py first.")
    for name, rows in [(f"metrics_{args.variant}.csv", metrics),
                       (f"threshold_sweep_{args.variant}.csv", sweep)]:
        with open(ROOT / "results" / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\nSaved results/metrics_{args.variant}.csv and results/threshold_sweep_{args.variant}.csv")


if __name__ == "__main__":
    main()
