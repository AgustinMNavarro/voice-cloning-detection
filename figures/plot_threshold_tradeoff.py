"""Plot the threshold trade-off (Figure 4.3) from the published detector scores.

For each transmission condition, the figure shows the share of clones accepted
as genuine (XTTS and Chatterbox) and the share of genuine segments rejected as
cloned, at the nine thresholds used in the report.

Run from the repository root:  python figures/plot_threshold_tradeoff.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = [0.0001, 0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999]
CONDITIONS = ["clean", "phone", "voip"]
TITLES = {"clean": "Clean", "phone": "Phone (G.711)", "voip": "VoIP (Opus)"}


def load(condition):
    xtts = pd.read_csv(ROOT / f"xtts-project/results/scores_{condition}.csv")
    chat = pd.read_csv(ROOT / f"chatterbox-experiment/results/scores_no_watermark_{condition}.csv")
    return {
        "XTTS clones accepted": xtts[xtts.label == "spoof"].p_real,
        "Chatterbox clones accepted": chat[chat.label == "spoof"].p_real,
        "genuine": xtts[xtts.label == "bonafide"].p_real,
    }


def rates(scores):
    rows = []
    for t in THRESHOLDS:
        row = {"threshold": t}
        for name in ("XTTS clones accepted", "Chatterbox clones accepted"):
            row[name] = 100 * (scores[name] >= t).mean()
        row["Genuine segments rejected"] = 100 * (scores["genuine"] < t).mean()
        rows.append(row)
    return pd.DataFrame(rows)


STYLE = {
    "XTTS clones accepted": dict(color="#1f77b4", marker="o", linestyle="-"),
    "Chatterbox clones accepted": dict(color="#ff7f0e", marker="s", linestyle="-"),
    "Genuine segments rejected": dict(color="#2ca02c", marker="^", linestyle="--"),
}

fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for ax, condition in zip(axes, CONDITIONS):
    df = rates(load(condition))
    df.to_csv(ROOT / f"figures/threshold_tradeoff_{condition}.csv", index=False)
    for name, style in STYLE.items():
        ax.plot(range(len(THRESHOLDS)), df[name], label=name, linewidth=2, markersize=5, **style)
    x05 = THRESHOLDS.index(0.5)
    ax.axvline(x05, color="grey", linewidth=1, linestyle=":")
    ax.text(x05, 61, "τ = 0.5", ha="center", va="bottom", fontsize=9, color="grey")
    ax.set_xticks(range(len(THRESHOLDS)))
    ax.set_xticklabels(["0.0001", "0.001", "0.01", "0.1", "0.5", "0.9", "0.99", "0.999", "0.9999"],
                       rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 60)
    ax.set_title(TITLES[condition], pad=16)
    ax.set_xlabel("Threshold τ (evenly spaced)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Errors (%)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
out = ROOT / "figures/threshold_tradeoff"
fig.savefig(f"{out}.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{out}.svg", bbox_inches="tight")
print(f"saved {out}.png and {out}.svg")
