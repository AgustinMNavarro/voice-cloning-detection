"""Plot clone similarity against reference duration (Figure 4.5).

Mean cosine similarity (XTTS speaker encoder) between each clone and the mean
embedding of the participant's genuine segments, for both cloners, with the
ceiling given by genuine segments compared with each other.

Run from the repository root:  python figures/plot_similarity_vs_duration.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
xtts = pd.read_csv(ROOT / "xtts-project/results/similarity.csv")
chat = pd.read_csv(ROOT / "chatterbox-experiment/results/similarity_no_watermark.csv")
ceiling = xtts[xtts.kind == "real"].similarity_to_real.mean()

rows = []
for name, df in [("XTTS", xtts), ("Chatterbox", chat)]:
    clones = df[df.kind == "clone"]
    for d, g in clones.groupby("ref_s"):
        s = g.similarity_to_real
        rows.append({"cloner": name, "ref_s": int(d), "mean": s.mean(), "sd": s.std(), "n": len(s)})
summary = pd.DataFrame(rows)
summary.to_csv(ROOT / "figures/similarity_vs_duration.csv", index=False)

STYLE = {"XTTS": dict(color="#1f77b4", marker="o"), "Chatterbox": dict(color="#ff7f0e", marker="s")}
OFFSET = {"XTTS": -1.2, "Chatterbox": 1.2}  # small horizontal shift so the error bars do not overlap
fig, ax = plt.subplots(figsize=(6, 4))
for name, g in summary.groupby("cloner", sort=False):
    ax.errorbar(g.ref_s + OFFSET[name], g["mean"], yerr=g.sd, label=f"{name} clones (mean ± SD)", linewidth=2,
                markersize=6, capsize=4, **STYLE[name])
ax.axhline(ceiling, color="grey", linestyle="--", linewidth=1.5,
           label=f"Genuine vs. genuine (ceiling, {ceiling:.2f})")
ax.set_xticks([15, 30, 60, 90])
ax.set_xlabel("Reference audio (seconds)")
ax.set_ylabel("Cosine similarity to the real voice")
ax.set_ylim(0.4, 1.0)
ax.grid(alpha=0.3)
ax.legend(frameon=False, loc="lower right")
out = ROOT / "figures/similarity_vs_duration"
fig.savefig(f"{out}.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{out}.svg", bbox_inches="tight")
print(f"saved {out}.png and {out}.svg")
