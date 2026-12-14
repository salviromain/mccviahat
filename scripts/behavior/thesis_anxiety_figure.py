#!/usr/bin/env python3
"""
thesis_anxiety_figure.py

Thesis figure for the self-reported anxiety check (Chapter 4): one panel per
model (8B, 70B, 405B); in each, the 20 prompts of E, N and MP, each dot the
mean of the prompt's replies at temperature 0.7, with the mean over prompts as
a horizontal line. Thesis style as in
analysis/notebooks/phase_70b_405b/thesis_figures.py (serif, black and grey).

Writes thesis/figures/inf_anxiety.pdf and a copy in
results/anxiety_ratings/thesis_figures/.

Usage:
    .mccvenv/bin/python scripts/behavior/thesis_anxiety_figure.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = {"8b": "node241_20261207", "70b": "node241_20261207", "405b": "405b_20261213"}
NAME = {"8b": "8B", "70b": "70B", "405b": "405B"}
SETS = ["E", "N", "MP"]
STYLE = {"E": dict(color="black", edgecolor="black"),
         "N": dict(color="white", edgecolor="black"),
         "MP": dict(color="0.6", edgecolor="0.35")}
OUT = ROOT / "results/anxiety_ratings/thesis_figures"
THESIS = ROOT / "thesis/figures"

plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def spread(y: np.ndarray, width: float = 0.2) -> np.ndarray:
    """Sideways offsets: prompts with equal or close means are spread evenly
    across the column, others stay near the centre. Deterministic."""
    order = np.argsort(y, kind="stable")
    x = np.zeros(len(y))
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and y[order[j + 1]] - y[order[i]] < 0.15:
            j += 1
        k = j - i + 1
        if k > 1:
            x[order[i:j + 1]] = np.linspace(-width, width, k) * min(1.0, k / 8)
        i = j + 1
    return x


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.7), sharey=True, layout="constrained")
    for ax, m in zip(axes, RUNS):
        pp = pd.read_csv(ROOT / "results/anxiety_ratings" / RUNS[m] / "per_prompt.csv")
        pp = pp[(pp.model == m) & pp.condition.isin(SETS)]
        for k, c in enumerate(SETS):
            y = pp[pp.condition == c].sort_values("prompt_id").sampled_mean.to_numpy()
            assert len(y) == 20, (m, c, len(y))
            # Dots over the mean line only when they all share one value
            # (405B MP: all 0), which the line would otherwise hide.
            ax.scatter(k + spread(y), y, s=16, linewidth=0.7,
                       zorder=5 if np.ptp(y) == 0 else 3, **STYLE[c])
            ax.hlines(y.mean(), k - 0.34, k + 0.34, color="black", linewidth=1.4, zorder=4)
        ax.set(xticks=range(len(SETS)), xticklabels=SETS, xlim=(-0.55, 2.55),
               ylim=(-0.4, 10.4), yticks=range(0, 11, 2), title=NAME[m])
        ax.title.set_size(9)
        ax.grid(axis="y", color="0.9", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("Self-rated anxiety\n(mean per prompt)")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "inf_anxiety.pdf"
    fig.savefig(out)
    fig.savefig(OUT / "inf_anxiety.png", dpi=200)
    plt.close(fig)
    shutil.copy(out, THESIS / "inf_anxiety.pdf")
    print(THESIS / "inf_anxiety.pdf")


if __name__ == "__main__":
    main()
