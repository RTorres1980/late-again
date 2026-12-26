"""Redraw docs/precision.png from docs/results-2024.json."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

r = json.load(open("docs/results-2024.json"))
names = ["last-year rule", "two-year rule", "logistic regression", "gradient boosting"]
labels = ["Late last year", "Two-year record", "Logistic\nregression", "Gradient\nboosting"]
values = [r["results"][n]["precision@1%"] * 100 for n in names]
base = r["results"][names[0]]["base_rate"] * 100
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
bars = ax.bar(labels, values, color=["#b8c0c8", "#b8c0c8", "#5b8fb0", "#0f4c5c"], width=0.62)
for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.0f}%", ha="center", weight="bold")
ax.axhline(base, color="#b4342d", lw=1.2, ls="--")
ax.annotate(f"Dashed line: picking at random, {base:.0f}%", (0, 0), (0, -0.27), xycoords="axes fraction",
            textcoords="axes fraction", color="#b4342d", fontsize=10)
ax.set_ylim(0, 52)
ax.set_yticks([])
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.set_title(f"Of the {r['budgets']['1%']:,} plans each method ranked riskiest, the share newly late in 2024",
             loc="left", fontsize=11.5, pad=12)
fig.tight_layout()
fig.savefig("docs/precision.png")
