"""Gold label mix per CMI bucket (explains why high-CMI tweets score higher).
Writes results/tables/label_by_cmi.csv and results/figures/label_by_cmi.png.
Run: python scripts/label_by_cmi.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["mono (0)", "low (0-20]", "medium (20-35]", "high (>35)"]
COLORS = {"negative": "#d1495b", "neutral": "#9aa5b1", "positive": "#2e86ab"}

rows = []
for split in ("val", "test"):
    d = pd.read_csv(ROOT / f"data/processed/{split}.csv")
    t = (pd.crosstab(d.cmi_bucket, d.label, normalize="index") * 100).round(1).loc[ORDER]
    t["n"] = d.cmi_bucket.value_counts()
    t.insert(0, "split", split)
    rows.append(t)
pd.concat(rows).to_csv(ROOT / "results/tables/label_by_cmi.csv")

t = rows[1]
fig, ax = plt.subplots(figsize=(7, 3.2))
left = pd.Series(0.0, index=ORDER)
for lab, c in COLORS.items():
    ax.barh(ORDER, t[lab], left=left, color=c, label=lab)
    for i, b in enumerate(ORDER):
        ax.text(left[b] + t.loc[b, lab] / 2, i, f"{t.loc[b, lab]:.0f}%", ha="center", va="center", color="white", fontsize=8)
    left += t[lab]
ax.set_xlabel("% of test tweets in bucket")
ax.set_title("Gold label mix by CMI bucket (test)", fontsize=10)
ax.legend(ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.45), frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "results/figures/label_by_cmi.png", dpi=200)
