"""Watermark check: does the Perth watermark change the detector's scores?

Compares, clip by clip, the raw Chatterbox output (no_watermark) with the SAME audio
plus the Perth watermark (watermark_twin), in each condition.
Also checks whether the twins are bit-identical to the first watermarked run
(clones/watermark/), i.e. whether generation with the same seed is deterministic on
this machine.

Needs numpy. Usage (from chatterbox-experiment/):  python3 scripts/compare_watermark.py
"""
import csv
import wave
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
T = 0.5


def scores(variant, cond):
    f = ROOT / "results" / f"scores_{variant}_{cond}.csv"
    with open(f, newline="") as fh:
        return {r["file"]: float(r["p_real"]) for r in csv.DictReader(fh)}


def read_pcm(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


for cond in ["clean", "phone", "voip"]:
    raw, wm = scores("no_watermark", cond), scores("watermark_twin", cond)
    keys = sorted(set(raw) & set(wm))
    a = np.array([raw[k] for k in keys]); b = np.array([wm[k] for k in keys])
    diff = np.abs(a - b)
    flips = [k for k in keys if (raw[k] >= T) != (wm[k] >= T)]
    print(f"[{cond}] {len(keys)} pairs | accepted at 0.5: no watermark {int((a >= T).sum())}, "
          f"with watermark {int((b >= T).sum())} | decision changed in {len(flips)} | "
          f"P(real) difference: median {np.median(diff):.6f}, max {diff.max():.6f}")
    for k in flips:
        print(f"    {k}: no watermark {raw[k]:.4f} -> with watermark {wm[k]:.4f}")

same, total = 0, 0
for f in sorted((ROOT / "clones" / "watermark_twin").glob("*.wav")):
    g = ROOT / "clones" / "watermark" / f.name
    if g.exists():
        total += 1
        x, y = read_pcm(f), read_pcm(g)
        same += int(len(x) == len(y) and np.array_equal(x, y))
print(f"\nDeterminism: {same}/{total} watermark_twin clips are identical to the first run (clones/watermark/)")
