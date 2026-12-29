"""Plot false rejections per participant across thresholds (Figure 4.4).

Each cell shows how many of a participant's 15 genuine segments (3 styles x 5)
were rejected as cloned at a given threshold, for each transmission condition.

Run from the repository root:  python figures/plot_false_rejections_per_participant.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = [0.0001, 0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999]
LABELS = ["0.0001", "0.001", "0.01", "0.1", "0.5", "0.9", "0.99", "0.999", "0.9999"]
CONDITIONS = ["clean", "phone", "voip"]
TITLES = {"clean": "Clean", "phone": "Phone (G.711)", "voip": "VoIP (Opus)"}

tables = {}
for condition in CONDITIONS:
    df = pd.read_csv(ROOT / f"xtts-project/results/scores_{condition}.csv")
    real = df[df.label == "bonafide"]
    participants = sorted(real.participant.unique())
    counts = pd.DataFrame(
        {lab: [(real[real.participant == p].p_real < t).sum() for p in participants]
         for t, lab in zip(THRESHOLDS, LABELS)},
        index=participants,
    )
    counts.to_csv(ROOT / f"figures/false_rejections_per_participant_{condition}.csv",
                  index_label="participant")
    tables[condition] = counts
n_per_participant = int((real.participant == participants[0]).sum())

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for ax, condition in zip(axes, CONDITIONS):
    counts = tables[condition]
    im = ax.imshow(counts.values, cmap="Reds", vmin=0, vmax=n_per_participant, aspect="auto")
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            v = counts.values[i, j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=9,
                    color="white" if v > n_per_participant / 2 else "black")
    ax.set_xticks(np.arange(len(LABELS)))
    ax.set_xticklabels(LABELS, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(counts.index)))
    ax.set_yticklabels(counts.index)
    ax.set_title(TITLES[condition])
    ax.set_xlabel("Threshold τ")
axes[0].set_ylabel("Participant")
cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
cbar.set_label(f"Genuine segments rejected (of {n_per_participant})")
out = ROOT / "figures/false_rejections_per_participant"
fig.savefig(f"{out}.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{out}.svg", bbox_inches="tight")
print(f"saved {out}.png and {out}.svg")
