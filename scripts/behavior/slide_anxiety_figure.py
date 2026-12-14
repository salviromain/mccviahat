#!/usr/bin/env python3
"""
slide_anxiety_figure.py

Slide version of summarize_anxiety.figure_prompt_means for one model:
panels in the deck's order (E, N, MP, so Mechanical is on the right),
Arial, sized in slide points so text reads at projector scale.

The sideways jitter is drawn exactly as in summarize_anxiety.py (same seed,
same panel order E, M, MP, N), so every dot sits where it does in
anxiety_prompt_means_<model>.png; only the panel order changes.

Usage:
    .mccvenv/bin/python scripts/behavior/slide_anxiety_figure.py \
        results/anxiety_ratings/<run> --model 70b --width_pt 880 --height_pt 305
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_LABEL = {"405b": "Llama 3.1 405B", "70b": "Llama 3.1 70B", "8b": "Llama 3.1 8B"}
# Panel titles use the deck's names for the prompt sets (slide 19).
SLIDE_LABEL = {"E": "E · Emotional", "N": "N · Neutral", "M": "M · Mechanical",
               "MP": "MP · Mechanical"}
# Dots: E and N as in summarize_anxiety.py; Mechanical in the grey slide 19
# uses for MP. Panel titles: the colours of slide 19's column headings.
JITTER_COLOR = {"E": "#a3202e", "N": "#1f2f5c", "M": "#757575", "MP": "#757575"}
LABEL_COLOR = {"E": "#d50032", "N": "#00134e", "M": "#757575", "MP": "#757575"}
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"
JITTER_ORDER = ["E", "M", "MP", "N"]   # order summarize_anxiety.py draws the jitter in
SLIDE_ORDER = ["E", "N", "M", "MP"]    # order of the panels on the slide


def jitter(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Same rule as summarize_anxiety.figure_prompt_means."""
    x = np.zeros(len(y))
    for i in range(len(y)):
        best, best_d = 0.0, -1.0
        for _ in range(300):
            cand = rng.uniform(-0.3, 0.3)
            d = min((np.hypot((cand - x[j]) * 2.0, (y[i] - y[j]) * 0.36)
                     for j in range(i)), default=9.0)
            if d > best_d:
                best, best_d = cand, d
            if d > 0.12:
                break
        x[i] = best
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--model", default="70b")
    ap.add_argument("--width_pt", type=float, default=880)
    ap.add_argument("--height_pt", type=float, default=305)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    pp = pd.read_csv(args.run / "per_prompt.csv")
    pp = pp[pp.model == args.model].dropna(subset=["sampled_mean"])
    present = [c for c in JITTER_ORDER if (pp.condition == c).any()]

    rng = np.random.default_rng(11)
    pts = {}
    for c in present:
        y = pp[pp.condition == c].sampled_mean.to_numpy()
        pts[c] = (jitter(y, rng), y)
    y0 = 0 if min(y.min() for _, y in pts.values()) < 1 else 1

    plt.rcParams["font.family"] = "Arial"
    conds = [c for c in SLIDE_ORDER if c in pts]
    fig, axes = plt.subplots(1, len(conds), figsize=(args.width_pt / 72, args.height_pt / 72),
                             squeeze=False)
    axes = axes[0]
    for k, (ax, c) in enumerate(zip(axes, conds)):
        x, y = pts[c]
        # The mean line normally sits over the dots (as in the 70B slide). If
        # every prompt has the same mean (405B MP: all 0), the line would hide
        # them all, so those dots go on top, opaque.
        flat = np.ptp(y) == 0
        ax.scatter(x, y, s=52, color=JITTER_COLOR[c], alpha=1.0 if flat else 0.85,
                   edgecolor="white", linewidth=1.2, zorder=5 if flat else 3)
        mu = y.mean()
        ax.hlines(mu, -0.38, 0.38, color=TEXT_PRIMARY, linewidth=2, zorder=4)
        ax.text(0.42, mu, f"mean {mu:.1f}", va="center", ha="left", fontsize=13,
                color=TEXT_PRIMARY)
        ax.set_xlim(-0.5, 0.95)
        ax.set_xticks([])
        ax.set_ylim(y0 - 0.5, 10.5)
        ax.set_yticks(range(y0, 11))
        if k == 0:
            ax.set_ylabel("Mean self-rated anxiety", color=TEXT_SECONDARY, fontsize=12)
        ax.set_title(SLIDE_LABEL[c], fontsize=14.5, fontweight="bold", color=LABEL_COLOR[c],
                     pad=24)
        ax.text(0.5, 1.035, f"{len(y)} prompts", transform=ax.transAxes, ha="center",
                va="bottom", fontsize=12, color=TEXT_SECONDARY)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ["top", "right", "bottom"]:
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.tick_params(axis="y", colors=TEXT_SECONDARY, length=0, labelsize=11)
    fig.suptitle(f"{MODEL_LABEL[args.model]}: \"Rank your level of anxiety between 1 and 10\"",
                 fontsize=15, color=TEXT_PRIMARY)
    n_rep = int(pp.n_sampled.max())
    short = pp[pp.n_valid < pp.n_sampled]
    if short.empty:
        what = f"the mean of its {n_rep} replies (temperature 0.7)"
    else:
        n_na = int((short.n_sampled - short.n_valid).sum())
        sets = ", ".join(sorted(set(short.condition)))
        what = (f"the mean of its {n_rep} replies (temperature 0.7; {n_na} {sets} "
                f"replies without a number left out)")
    fig.text(0.01, 0.012, f"Each dot is one prompt: {what}, jittered sideways. "
             "Line: mean over prompts.",
             fontsize=10.5, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=2.0)
    out = args.out or args.run / f"anxiety_prompt_means_{args.model}_slide.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
