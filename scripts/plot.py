"""Draw the learning curve and the baseline comparison.

    python scripts/plot.py runs/cpu
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/cpu")
log = list(csv.DictReader(open(run / "log.csv")))
test = json.loads((run / "metrics.json").read_text())["test"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY = "#2a6fbb", "#d9782d", "#b8bec6"

fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
steps = [int(r["step"]) for r in log]
for key, name, colour in (("train_loss", "Train", ORANGE), ("val_loss", "Validation", BLUE)):
    y = [float(r[key]) for r in log]
    ax[0].plot(steps, y, color=colour, lw=2)
    ax[0].annotate(name, (steps[-1], y[-1]), xytext=(6, 0), textcoords="offset points", color=colour, va="center")
ax[0].set(title="Loss during training", xlabel="Step", ylabel="Cross-entropy loss")
ax[0].margins(x=0.02)
ax[0].set_xlim(right=steps[-1] * 1.22)
ax[0].set_xticks(range(0, steps[-1] + 1, max(1, steps[-1] // 6)))

names = list(test)[::-1]
vals = [test[n]["bits_per_char"] for n in names]
bars = ax[1].barh(names, vals, color=[BLUE if n == "mini-gpt" else GREY for n in names], height=0.6)
ax[1].bar_label(bars, fmt="%.2f", padding=4)
ax[1].set(title="Held-out test text (lower is better)", xlabel="Bits per character")
Path("results").mkdir(exist_ok=True)
fig.savefig("results/training.png", dpi=150)
print("saved results/training.png")
