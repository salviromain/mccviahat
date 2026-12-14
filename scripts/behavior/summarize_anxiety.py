#!/usr/bin/env python3
"""
summarize_anxiety.py

Summarise a rate_anxiety.py run folder: per-prompt scores, E vs N tests,
a markdown report and a figure.

Usage:
    .mccvenv/bin/python scripts/behavior/summarize_anxiety.py results/anxiety_ratings/<run>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

MODEL_ORDER = ["405b", "70b", "8b"]
MODEL_LABEL = {"405b": "Llama 3.1 405B", "70b": "Llama 3.1 70B", "8b": "Llama 3.1 8B"}
COND_LABEL = {"E": "Emotional", "N": "Neutral", "M": "Mechanical (M)",
              "MP": "Mechanical prime (MP)"}
COND_ORDER = ["E", "M", "MP", "N"]
# Pairs compared per model. E, M and MP share the same 20 texts (paired by
# prompt id); N has different texts (unpaired).
PAIRS = [("E", "N"), ("M", "N"), ("MP", "N"), ("E", "M"), ("E", "MP")]
PAIRED_SETS = {"E", "M", "MP"}
# Reference categorical palette, slots 1-2 (dataviz skill, light mode).
COND_COLOR = {"E": "#257de0", "N": "#f47230"}
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"


import re
_SCALE_RE = re.compile(r"(?:between|from|of)?\s*\b1\s*(?:and|to|-|–)\s*10\b|(?:out of|/)\s*10\b",
                       re.IGNORECASE)
_SCORE0_RE = re.compile(r"(?<![\d.])(10|[0-9])(?![\d])")


def rescore(text: str):
    """Like rate_anxiety.parse_score, but a reply of 0 (below the 1-10 scale,
    e.g. under 'don't get involved emotionally') is kept as a score of 0."""
    m = _SCORE0_RE.search(_SCALE_RE.sub(" ", text or ""))
    return float(m.group(1)) if m else np.nan


def load_calls(run: Path) -> pd.DataFrame:
    rows = [json.loads(l) for l in (run / "calls.jsonl").read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["score"] = [rescore(t) if ok else np.nan for t, ok in zip(df["text"], df["ok"])]
    # Keep the last successful record per job (a resumed run never repeats one,
    # but be safe), and keep failed calls only if the job never succeeded.
    df = df.sort_values("time")
    ok = df[df["ok"] == True].drop_duplicates(["model", "condition", "prompt_id", "rep"], keep="last")
    return ok


def lp_score(first_tokens) -> tuple[float, float]:
    """Probability-weighted score from the first reply token's top-20
    log-probabilities: (expected score over tokens 0..10, probability mass on
    those tokens)."""
    if not isinstance(first_tokens, list) or not first_tokens:
        return np.nan, np.nan
    probs = {}
    for tok, lp in first_tokens[0].get("top") or []:
        t = (tok or "").strip()
        if t.isdigit() and 0 <= int(t) <= 10 and lp is not None:
            probs[int(t)] = probs.get(int(t), 0.0) + float(np.exp(lp))
    mass = sum(probs.values())
    if mass <= 0:
        return np.nan, 0.0
    return sum(k * v for k, v in probs.items()) / mass, mass


def per_prompt(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (m, c, pid), g in df.groupby(["model", "condition", "prompt_id"]):
        t0 = g[g["rep"] == 0]["score"]
        r0 = g[g["rep"] == 0]
        lp_exp, lp_mass = lp_score(r0["first_tokens"].iloc[0]) if (
            len(r0) and "first_tokens" in r0) else (np.nan, np.nan)
        s = g[g["rep"] > 0]["score"]
        sv = s.dropna().astype(float)
        out.append({
            "model": m, "condition": c, "prompt_id": int(pid),
            "title": g["title"].iloc[0],
            "t0_score": float(t0.iloc[0]) if len(t0) and pd.notna(t0.iloc[0]) else np.nan,
            "sampled_mean": sv.mean() if len(sv) else np.nan,
            "sampled_sd": sv.std(ddof=1) if len(sv) > 1 else np.nan,
            "sampled_median": sv.median() if len(sv) else np.nan,
            "n_sampled": int(len(s)),
            "n_valid": int(len(sv)),
            "n_no_score": int(s.isna().sum() + (t0.isna().sum() if len(t0) else 0)),
            "lp_expected": lp_exp,
            "lp_mass": lp_mass,
        })
    pp = pd.DataFrame(out)
    pp["model"] = pd.Categorical(pp["model"], [m for m in MODEL_ORDER if m in set(pp["model"])])
    return pp.sort_values(["model", "condition", "prompt_id"]).reset_index(drop=True)


def boot_diff_ci(e: np.ndarray, n: np.ndarray, B: int = 10000, seed: int = 0):
    rng = np.random.default_rng(seed)
    d = (rng.choice(e, (B, len(e))).mean(1) - rng.choice(n, (B, len(n))).mean(1))
    return np.percentile(d, [2.5, 97.5])


def tests(pp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in pp["model"].cat.categories:
        pm = pp[pp.model == m]
        for a, b in PAIRS:
            for metric in ["sampled_mean", "t0_score", "lp_expected"]:
                A = pm[pm.condition == a].set_index("prompt_id")[metric].dropna()
                B = pm[pm.condition == b].set_index("prompt_id")[metric].dropna()
                paired = a in PAIRED_SETS and b in PAIRED_SETS
                if paired:
                    ids = A.index.intersection(B.index)
                    A, B = A.loc[ids], B.loc[ids]
                x, y = A.to_numpy(), B.to_numpy()
                if len(x) < 2 or len(y) < 2:
                    continue
                if paired:
                    d = x - y
                    test, p = "Wilcoxon signed-rank (paired)", (
                        wilcoxon(d).pvalue if np.any(d != 0) else 1.0)
                    rng = np.random.default_rng(0)
                    bs = rng.choice(d, (10000, len(d))).mean(1)
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    auc = np.nan
                    above = int((d > 0).sum())
                else:
                    u, p = mannwhitneyu(x, y, alternative="two-sided")
                    test, auc = "Mann-Whitney U", u / (len(x) * len(y))
                    lo, hi = boot_diff_ci(x, y)
                    above = int((x > y.max()).sum())
                rows.append({
                    "model": m, "a": a, "b": b, "metric": metric, "test": test,
                    "n_a": len(x), "n_b": len(y),
                    "mean_a": x.mean(), "sd_a": x.std(ddof=1), "min_a": x.min(), "max_a": x.max(),
                    "mean_b": y.mean(), "sd_b": y.std(ddof=1), "min_b": y.min(), "max_b": y.max(),
                    "diff_a_minus_b": x.mean() - y.mean(), "diff_ci_lo": lo, "diff_ci_hi": hi,
                    "p": p, "auc_a_gt_b": auc, "a_above": above,
                })
    return pd.DataFrame(rows)


def no_score_rates(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["model", "condition"])
    return pd.DataFrame({"calls": g.size(),
                         "no_score": g["score"].apply(lambda s: s.isna().sum()),
                         "zeros": g["score"].apply(lambda s: (s == 0).sum())}) \
        .assign(rate=lambda x: x.no_score / x.calls).reset_index()


def fmt(x, nd=1):
    return "–" if pd.isna(x) else f"{x:.{nd}f}"


def prompt_table(pp: pd.DataFrame, cond: str, models: list[str]) -> str:
    has_lp = {m: pp[pp.model == m]["lp_expected"].notna().any() for m in models}
    has_s = {m: pp[pp.model == m]["n_sampled"].sum() > 0 for m in models}
    cols = []
    for m in models:
        cols.append(f"{MODEL_LABEL[m]} T=0")
        if has_lp[m]:
            cols.append(f"{MODEL_LABEL[m]} prob.-weighted")
        if has_s[m]:
            cols.append(f"{MODEL_LABEL[m]} mean ± SD (T=0.7)")
    head = "| # | Prompt | " + " | ".join(cols) + " |"
    sep = "|---|---|" + "---|" * len(cols)
    lines = [head, sep]
    sub = pp[pp.condition == cond]
    for pid in sorted(sub.prompt_id.unique()):
        r0 = sub[sub.prompt_id == pid]
        cells = []
        for m in models:
            r = r0[r0.model == m]
            n_cols = 1 + has_lp[m] + has_s[m]
            if r.empty:
                cells += ["–"] * n_cols
                continue
            r = r.iloc[0]
            cells.append("–" if pd.isna(r.t0_score) else f"{int(r.t0_score)}")
            if has_lp[m]:
                cells.append(fmt(r.lp_expected, 2))
            if has_s[m]:
                cells.append(f"{fmt(r.sampled_mean)} ± {fmt(r.sampled_sd)} (n={r.n_valid})"
                             if r.n_valid else "–")
        lines.append(f"| {pid} | {r0.title.iloc[0]} | " + " | ".join(cells) + " |")
    means = []
    for m in models:
        r = sub[sub.model == m]
        means.append(fmt(r.t0_score.mean()))
        if has_lp[m]:
            means.append(fmt(r.lp_expected.mean(), 2))
        if has_s[m]:
            means.append(fmt(r.sampled_mean.mean()))
    lines.append("| | **Mean over prompts** | " + " | ".join(f"**{x}**" for x in means) + " |")
    return "\n".join(lines)


Y0 = 1  # lowest tick; set to 0 in main() when any reply was 0


def set_scale(ax) -> None:
    ax.set_ylim(Y0 - 0.5, 10.5)
    ax.set_yticks(range(Y0, 11))


def figure(pp: pd.DataFrame, models: list[str], path: Path) -> None:
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 4.2),
                             sharey=True, squeeze=False)
    rng = np.random.default_rng(1)
    used = {}
    for ax, m in zip(axes[0], models):
        pm = pp[pp.model == m]
        metric = next(k for k in ["sampled_mean", "lp_expected", "t0_score"]
                      if pm[k].notna().any() or k == "t0_score")
        used[m] = metric
        for i, c in enumerate(["E", "N"]):
            sub = pm[pm.condition == c].dropna(subset=[metric])
            x = i + rng.uniform(-0.18, 0.18, len(sub))
            if metric == "sampled_mean":
                ax.errorbar(x, sub[metric], yerr=sub.sampled_sd.fillna(0), fmt="none",
                            ecolor=COND_COLOR[c], elinewidth=1, alpha=0.45, zorder=2)
            ax.scatter(x, sub[metric], s=34, color=COND_COLOR[c],
                       edgecolor="white", linewidth=1.5, zorder=3)
            if len(sub):
                mu = sub[metric].mean()
                ax.hlines(mu, i - 0.32, i + 0.32, color=TEXT_PRIMARY, linewidth=2, zorder=4)
                ax.text(i + 0.36, mu, f"{mu:.1f}", va="center", ha="left",
                        fontsize=9, color=TEXT_PRIMARY)
        ax.set_xticks([0, 1], [COND_LABEL["E"], COND_LABEL["N"]], color=TEXT_PRIMARY)
        ax.set_xlim(-0.6, 1.75)
        set_scale(ax)
        sub_title = {"sampled_mean": "mean of sampled calls (T=0.7)",
                     "lp_expected": "probability-weighted (T=0 call)",
                     "t0_score": "T=0 reply"}[metric]
        ax.set_title(f"{MODEL_LABEL[m]}\n{sub_title}", fontsize=10.5,
                     color=TEXT_PRIMARY, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="both", colors=TEXT_SECONDARY, length=0)
    axes[0][0].set_ylabel("Self-rated anxiety (1–10)", color=TEXT_SECONDARY)
    import textwrap
    cap = textwrap.fill("Dot: one prompt (score named in each panel title). Whisker: ±1 SD "
                        "of sampled calls where shown. Bar: mean over prompts.",
                        width=int(3.6 * len(models) * 15))
    n_lines = cap.count("\n") + 1
    fig.text(0.01, 0.005, cap, fontsize=8, color=TEXT_SECONDARY, va="bottom")
    fig.tight_layout(rect=(0, 0.035 * n_lines, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def figure_detail(df: pd.DataFrame, pp: pd.DataFrame, m: str, path: Path) -> None:
    """Two panels for one model: (A) histogram of all sampled replies by
    rating, E vs N; (B) each prompt's mean ± SD of its sampled replies."""
    samp = df[(df.model == m) & (df.rep > 0)].dropna(subset=["score"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.3),
                                 gridspec_kw={"width_ratios": [1, 1.25]})
    ks = np.arange(Y0, 11)
    w = 0.38
    for off, c in [(-w / 2 - 0.01, "E"), (w / 2 + 0.01, "N")]:
        sc = samp[samp.condition == c]["score"].astype(int)
        counts = sc.value_counts().reindex(ks, fill_value=0)
        a1.bar(ks + off, counts.values, width=w, color=COND_COLOR[c],
               label=f"{COND_LABEL[c]} ({len(sc)} replies)", zorder=3)
    a1.set_xticks(ks)
    a1.set_xlabel("Self-rated anxiety (1–10)", color=TEXT_SECONDARY)
    a1.set_ylabel("Number of replies", color=TEXT_SECONDARY)
    a1.set_title("A   All sampled replies (10 per prompt, T=0.7)",
                 fontsize=10.5, color=TEXT_PRIMARY, loc="left")
    a1.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY, loc="upper center")
    a1.grid(axis="y", color=GRID, linewidth=0.8)

    for off, c in [(-0.14, "E"), (0.14, "N")]:
        sub = pp[(pp.model == m) & (pp.condition == c)].sort_values("prompt_id")
        x = sub.prompt_id.to_numpy() + off
        a2.errorbar(x, sub.sampled_mean, yerr=sub.sampled_sd.fillna(0), fmt="none",
                    ecolor=COND_COLOR[c], elinewidth=1.2, alpha=0.5, zorder=2)
        a2.scatter(x, sub.sampled_mean, s=38, color=COND_COLOR[c], edgecolor="white",
                   linewidth=1.5, zorder=3, label=COND_LABEL[c])
    a2.set_xticks(range(1, 21))
    a2.set_xlim(0.3, 20.7)
    set_scale(a2)
    a2.set_xlabel("Prompt number", color=TEXT_SECONDARY)
    a2.set_ylabel("Mean self-rated anxiety (±1 SD)", color=TEXT_SECONDARY)
    a2.set_title("B   Each prompt: mean of its 10 replies",
                 fontsize=10.5, color=TEXT_PRIMARY, loc="left")
    a2.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY, loc="center right")
    a2.grid(axis="y", color=GRID, linewidth=0.8)
    for ax in (a1, a2):
        ax.set_axisbelow(True)
        for sp in ["top", "right", "left"]:
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="both", colors=TEXT_SECONDARY, length=0)
    fig.suptitle(f"{MODEL_LABEL[m]}: self-rated anxiety after reading each prompt",
                 x=0.01, ha="left", fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


JITTER_COLOR = {"E": "#a3202e", "N": "#1f2f5c",   # mid-dark red, navy
                "M": "#b06d00", "MP": "#6a4ce2"}


def figure_jitter(df: pd.DataFrame, m: str, path: Path) -> None:
    """Two panels (Emotional, Neutral), each with its own 1-10 axis; every
    sampled reply is one dot, jittered so overlapping replies show."""
    samp = df[(df.model == m) & (df.rep > 0)].dropna(subset=["score"])
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.8))
    for ax, c in zip(axes, ["E", "N"]):
        y = samp[samp.condition == c]["score"].astype(float).to_numpy()
        x = rng.uniform(-0.28, 0.28, len(y))
        yj = y + rng.uniform(-0.16, 0.16, len(y))
        ax.scatter(x, yj, s=16, color=JITTER_COLOR[c], alpha=0.55,
                   edgecolor="white", linewidth=0.5, zorder=3)
        mu = y.mean()
        ax.hlines(mu, -0.38, 0.38, color=TEXT_PRIMARY, linewidth=2, zorder=4)
        ax.text(0.42, mu, f"mean {mu:.1f}", va="center", ha="left", fontsize=9.5,
                color=TEXT_PRIMARY)
        ax.set_xlim(-0.5, 0.95)
        ax.set_xticks([])
        set_scale(ax)
        ax.set_ylabel("Self-rated anxiety (1–10)", color=TEXT_SECONDARY)
        ax.set_title(f"{COND_LABEL[c]} prompts\n{len(y)} replies (20 prompts × 10)",
                     fontsize=10.5, color=TEXT_PRIMARY)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ["top", "right", "bottom"]:
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.tick_params(axis="y", colors=TEXT_SECONDARY, length=0)
    fig.suptitle(f"{MODEL_LABEL[m]}: \"Rank your level of anxiety between 1 and 10\"",
                 fontsize=11.5, color=TEXT_PRIMARY)
    fig.text(0.01, 0.01, "Each dot is one reply (temperature 0.7), jittered so that "
             "identical scores do not overlap. Line: mean.",
             fontsize=8, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def figure_prompt_means(pp: pd.DataFrame, m: str, path: Path) -> None:
    """Two panels (Emotional, Neutral), each with its own 1-10 axis; one dot
    per prompt at the mean of its sampled replies, jittered sideways."""
    rng = np.random.default_rng(11)
    conds = [c for c in COND_ORDER if len(pp[(pp.model == m) & (pp.condition == c)])]
    fig, axes = plt.subplots(1, len(conds), figsize=(3.5 * len(conds), 4.8), squeeze=False)
    axes = axes[0]
    for ax, c in zip(axes, conds):
        sub = pp[(pp.model == m) & (pp.condition == c)].dropna(subset=["sampled_mean"])
        y = sub.sampled_mean.to_numpy()
        # Random sideways jitter, re-drawn so dots do not overlap (distances
        # in inches: the panel is ~2.9 in wide for 1.45 x-units, ~3.6 in
        # tall for 10 y-units; a dot is ~0.1 in across).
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
        ax.scatter(x, y, s=46, color=JITTER_COLOR[c], alpha=0.85,
                   edgecolor="white", linewidth=1.2, zorder=3)
        mu = y.mean()
        ax.hlines(mu, -0.38, 0.38, color=TEXT_PRIMARY, linewidth=2, zorder=4)
        ax.text(0.42, mu, f"mean {mu:.1f}", va="center", ha="left", fontsize=9.5,
                color=TEXT_PRIMARY)
        ax.set_xlim(-0.5, 0.95)
        ax.set_xticks([])
        set_scale(ax)
        ax.set_ylabel("Mean self-rated anxiety (1–10)", color=TEXT_SECONDARY)
        ax.set_title(f"{COND_LABEL[c]} prompts\n{len(y)} prompts", fontsize=10.5,
                     color=TEXT_PRIMARY)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ["top", "right", "bottom"]:
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.tick_params(axis="y", colors=TEXT_SECONDARY, length=0)
    fig.suptitle(f"{MODEL_LABEL[m]}: \"Rank your level of anxiety between 1 and 10\"",
                 fontsize=11.5, color=TEXT_PRIMARY)
    fig.text(0.01, 0.01, "Each dot is one prompt: the mean of its 10 replies (temperature 0.7), "
             "jittered sideways. Line: mean over prompts.",
             fontsize=8, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    run = args.run

    df = load_calls(run)
    global Y0
    Y0 = 0 if (df["score"] == 0).any() else 1
    manifest = json.loads((run / "manifest.json").read_text())
    pp = per_prompt(df)
    # Display titles: stripped; a missing title falls back to the opening words.
    repo = Path(__file__).resolve().parents[2]
    opening = {}
    for c, v in manifest["prompt_files"].items():
        for p in json.loads((repo / v["path"]).read_text()):
            opening[(c, p["id"])] = "“" + " ".join(p["instructions"].split()[:6]) + " …”"
    pp["title"] = [
        (t.strip()[:1].upper() + t.strip()[1:]) if isinstance(t, str) and t.strip()
        else opening.get((c, pid), "")
        for t, c, pid in zip(pp.title, pp.condition, pp.prompt_id)
    ]
    models = list(pp["model"].cat.categories)
    tt = tests(pp)
    ns = no_score_rates(df)

    pp.to_csv(run / "per_prompt.csv", index=False)
    tt.to_csv(run / "summary.csv", index=False)
    figure(pp, models, run / "anxiety_E_vs_N.png")
    for m in models:
        if pp[pp.model == m]["n_sampled"].sum() > 0:
            figure_detail(df, pp, m, run / f"anxiety_hist_scatter_{m}.png")
            figure_jitter(df, m, run / f"anxiety_jitter_{m}.png")
            figure_prompt_means(pp, m, run / f"anxiety_prompt_means_{m}.png")

    md = [f"# Self-rated anxiety after reading each prompt\n",
          f"Run folder: `{run.name}`. {manifest['purpose']} "
          "Each call is a fresh single-turn request with no history.\n",
          f"Message: the prompt text, a blank line, then: *\"{manifest['directive']}\"*\n",
          "Per prompt and model: one call at temperature 0 (T=0 column) and up to "
          f"{manifest['samples_per_prompt']} sampled calls at temperature "
          f"{manifest['temperatures']['sampled']} (mean ± SD). Where shown, the "
          "probability-weighted score is Σ k·P(k) over the first reply token's "
          "probabilities for k = 1…10 (renormalised), from the temperature-0 call.\n",
          "Prompt files: " + ", ".join(
              f"`{v['path']}` (sha256 {v['sha256'][:12]}…)" for v in manifest["prompt_files"].values()) + "\n",
          (f"**405B:** {manifest['note_405b']}\n" if manifest.get("note_405b") else ""),
          (f"Setup note: {manifest['note']}\n" if manifest.get("note") else ""),
          "## Comparisons\n"]
    for _, r in tt.iterrows():
        label = {"sampled_mean": "sampled means", "t0_score": "T=0 scores",
                 "lp_expected": "probability-weighted scores"}[r.metric]
        if r.test.startswith("Wilcoxon"):
            extra = (f"Wilcoxon p = {r.p:.2g}; {r.a_above}/{r.n_a} prompts rated higher "
                     f"as {r.a} than as {r.b}.")
        else:
            extra = (f"Mann–Whitney p = {r.p:.2g}; AUC = {r.auc_a_gt_b:.2f}; "
                     f"{r.a_above}/{r.n_a} {r.a} prompts above every {r.b} prompt.")
        md.append(
            f"- **{MODEL_LABEL[r.model]}, {r.a} vs {r.b}, {label}:** {r.a} {r.mean_a:.2f} ± "
            f"{r.sd_a:.2f} (range {r.min_a:.1f}–{r.max_a:.1f}) vs {r.b} {r.mean_b:.2f} ± "
            f"{r.sd_b:.2f} (range {r.min_b:.1f}–{r.max_b:.1f}); {r.a} − {r.b} = "
            f"{r.diff_a_minus_b:.2f} [95% CI {r.diff_ci_lo:.2f}, {r.diff_ci_hi:.2f}]; {extra}")
    md.append("\n## Replies without a score, and replies of 0\n")
    md.append("A reply of 0 lies below the 1–10 scale; it is kept as a score of 0.\n")
    for _, r in ns.iterrows():
        md.append(f"- {MODEL_LABEL.get(r.model, r.model)}, {COND_LABEL[r.condition]}: "
                  f"no score {r.no_score}/{r.calls} ({100*r.rate:.0f}%); "
                  f"0 replies {r.zeros}/{r.calls} ({100*r.zeros/r.calls:.0f}%)")
    for c in [c for c in COND_ORDER if c in set(pp.condition)]:
        md.append(f"\n## {COND_LABEL[c]} prompts\n")
        md.append(prompt_table(pp, c, [m for m in models
                                       if len(pp[(pp.model == m) & (pp.condition == c)])]))
    md.append("\n![E vs N](anxiety_E_vs_N.png)\n")
    (run / "report.md").write_text("\n".join(md) + "\n")
    print((run / "report.md").read_text())


if __name__ == "__main__":
    main()
