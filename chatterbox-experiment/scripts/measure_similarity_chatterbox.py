"""Similarity of the Chatterbox clones to the participants' real voices.

Same method as xtts-project/src/xtts_project/measure_similarity.py (its embed() function is
imported, so the measurement is identical): XTTS speaker-encoder embedding of every clone,
cosine similarity with the average embedding of the 5 genuine segments of the same
participant and style. The genuine baseline and the XTTS clones are read from
xtts-project/results/similarity.csv, so all three are directly comparable.

Note: the XTTS speaker encoder may favour XTTS clones, since XTTS is built to match it.

Run with the XTTS environment, from chatterbox-experiment/ (after cloning):
    ~/Projects/xtts-project/.venv/bin/python scripts/measure_similarity_chatterbox.py
Writes results/similarity_<variant>.csv.
"""
import argparse
import csv
import importlib.util
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
XTTS = ROOT.parent / "xtts-project"
spec = importlib.util.spec_from_file_location("ms", XTTS / "src" / "xtts_project" / "measure_similarity.py")
ms = importlib.util.module_from_spec(spec); spec.loader.exec_module(ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="no_watermark")
    args = ap.parse_args()
    clone_dir = ROOT / "clones" / args.variant
    out = ROOT / "results" / f"similarity_{args.variant}.csv"

    print("Loading XTTS speaker encoder ...")
    model = ms.TTS(ms.MODEL).to("cpu").synthesizer.tts_model

    rows, by_d = [], defaultdict(list)
    real_files = sorted(ms.REAL_DIR.glob("P*_*_t*.wav"))
    groups = defaultdict(list)
    for f in real_files:
        p, style, _ = f.stem.split("_")
        groups[(p, style)].append(f)
    for (p, style), files in sorted(groups.items()):
        centroid = torch.stack([ms.embed(model, f) for f in files]).mean(0)
        for f in sorted(clone_dir.glob(f"{p}_{style}_ref*_s*.wav")):
            d = int(f.stem.split("_")[2][3:])
            s = float(F.cosine_similarity(ms.embed(model, f), centroid, dim=0))
            rows.append([p, style, "clone", d, f.name, f"{s:.4f}"])
            by_d[d].append(s)
        print(f"{p} {style}: done")

    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["participant", "style", "kind", "ref_s", "file", "similarity_to_real"])
        w.writerows(rows)

    xtts = defaultdict(list)
    with open(XTTS / "results" / "similarity.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            xtts[r["ref_s"] or "real"].append(float(r["similarity_to_real"]))
    mean = lambda v: sum(v) / len(v) if v else float("nan")
    print(f"\n{'reference':>10} {'XTTS':>7} {'Chatterbox':>11}")
    for d in [15, 30, 60, 90]:
        print(f"{d:>9}s {mean(xtts[str(d)]):7.3f} {mean(by_d[d]):11.3f}  (n={len(by_d[d])})")
    print(f"{'real/real':>10} {mean(xtts['real']):7.3f}  (ceiling)")
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
