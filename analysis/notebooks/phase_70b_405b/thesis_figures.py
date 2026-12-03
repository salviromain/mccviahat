"""Thesis figures for Chapter 6 and Appendix (revised 2 Dec 2026), in the thesis style (serif, black/grey).

  res_en_forest.pdf       E vs N over whole recordings: gap with 95% interval, 5 datasets x 3 features
  res_phase_forest.pdf    E vs N per phase (reading, generation), 3 full-trace datasets x 3 features
  res_phase_machines.pdf  per-round E vs N while reading, by machine: 405B per cycle, 70B variance
  phase_ipc_example.pdf   one 405B prompt: smoothed IPC and the two phases
  res_mp_expected.pdf     MP over whole recordings beside the gap its extra tokens predict (appendix)

Writes to thesis/figures/ and results/phase_70b_405b/figures/.
Run: MPLBACKEND=Agg .mccvenv/bin/python analysis/notebooks/phase_70b_405b/thesis_figures.py
"""
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase_70b_405b/figures"
THESIS = ROOT / "thesis/figures"
PRIM = ROOT / "results/primary_matched_405b"
PHASE = ROOT / "results/phase_70b_405b"
FEAT = ROOT / "data/features/fulltrace"
BATCH = {"fulltrace_8b": "batch_014_8b_fulltrace", "fulltrace_70b": "batch_012_70b",
         "fulltrace_405b": "batch_013_405b"}
ORDER = ["pertrial_8b", "pertrial_70b", "fulltrace_8b", "fulltrace_70b", "fulltrace_405b"]
NICE = {"pertrial_8b": "8B per-trial", "pertrial_70b": "70B per-trial", "fulltrace_8b": "8B full-trace",
        "fulltrace_70b": "70B full-trace", "fulltrace_405b": "405B full-trace"}
FEATURES = ["Throttle per cycle", "Mean throttle rate", "Throttle variance"]
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    shutil.copy(OUT / name, THESIS / name)


def bars(ax, x, lo, hi, y, **kw):
    ax.errorbar(x, y, xerr=[np.subtract(x, lo), np.subtract(hi, x)], capsize=2.5, lw=1, ms=4, **kw)


def en_forest():
    r = pd.read_csv(PRIM / "all_results.csv")
    en = r[r.comparison.eq("E vs N")]
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.4), sharey=True, layout="constrained")
    for ax, f in zip(axes, FEATURES):
        rows = en[en.outcome.eq(f)].set_index("dataset").loc[ORDER]
        y = np.arange(len(rows))[::-1]
        ax.axvline(0, color="0.6", lw=0.8)
        bars(ax, rows.pct_gap, rows.pct_low, rows.pct_high, y, fmt="o", color="black")
        ax.set(yticks=y, yticklabels=[NICE[d] for d in rows.index], title=f, xlabel="E vs N, difference (%)")
        ax.title.set_size(9)
    save(fig, "res_en_forest.pdf")


def phase_forest():
    r = pd.read_csv(PHASE / "results.csv")
    h = pd.read_csv(PHASE / "holm_all.csv").set_index(["dataset", "phase", "outcome", "statistic"]).p_holm
    en = r[r.comparison.eq("E vs N")]
    rows_spec = [(ds, ph) for ds in BATCH for ph in ("Prompt processing", "Output generation")]
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.9), sharey=True, layout="constrained")
    for ax, f in zip(axes, FEATURES):
        ax.axvline(0, color="0.6", lw=0.8)
        ys, labels = [], []
        for i, (ds, ph) in enumerate(rows_spec):
            y = len(rows_spec) - 1 - i - (i // 2) * 0.5
            row = en[(en.dataset == ds) & (en.phase == ph) & (en.outcome == f)].iloc[0]
            reading = ph == "Prompt processing"
            bars(ax, [row.pct_gap], [row.pct_low], [row.pct_high], [y], fmt="o" if reading else "s",
                 color="black" if reading else "0.55", mfc="black" if reading else "white")
            if h[(ds, ph, f, "gap")] < .05:
                ax.text(row.pct_high, y + .12, " *", va="center", fontsize=10)
            ys.append(y)
            labels.append(f"{NICE[ds].split()[0]} {'reading' if reading else 'generation'}")
        ax.set(yticks=ys, yticklabels=labels, title=f, xlabel="E vs N, difference (%)")
        ax.title.set_size(9)
    save(fig, "res_phase_forest.pdf")


def traces(ds):
    t = pd.read_csv(FEAT / BATCH[ds] / "phases/traces.csv")
    code = t.run_label.str.extract(r"^(\d+)_(\d+)(e|n|mp)$")
    t["node"], t["round_id"] = code[0], code[0] + "/" + code[1]
    return t


def phase_machines():
    panels = [("fulltrace_405b", "pp_per_cycle", "405B, reading, throttle per cycle", "lower"),
              ("fulltrace_70b", "pp_variance", "70B, reading, throttle variance", "higher")]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.7), layout="constrained")
    out = {}
    for ax, (ds, col, title, word) in zip(axes, panels):
        t = traces(ds)
        w = t.pivot(index="round_id", columns="condition", values=col)
        w["node"] = [i.split("/")[0] for i in w.index]
        w["gap"] = 100 * np.expm1(np.log(w.emotional) - np.log(w.neutral))
        nodes = sorted(w.node.unique())
        for k, nd in enumerate(nodes):
            y = len(nodes) - 1 - k
            g = w[w.node.eq(nd)].gap
            ax.scatter(g, y + np.linspace(-.18, .18, len(g)), s=10, color="0.45", linewidth=0, zorder=3)
            ax.plot([g.mean()] * 2, [y - .3, y + .3], color="black", lw=2, zorder=4)
            n = int((g < 0).sum() if word == "lower" else (g > 0).sum())
            ax.text(1.01, y, f"{n}/{len(g)}", transform=ax.get_yaxis_transform(), va="center", fontsize=8)
            out[(ds, nd)] = (round(g.mean(), 2), n, len(g))
        ax.axvline(0, color="0.6", lw=0.8)
        ax.set(yticks=range(len(nodes))[::-1], yticklabels=[f"machine {n}" for n in nodes], title=title,
               xlabel="E vs N in one round (%)")
        ax.text(1.01, len(nodes) - .4, f"E {word}", transform=ax.get_yaxis_transform(), fontsize=7.5, color="0.4")
        ax.title.set_size(9)
    save(fig, "res_phase_machines.pdf")
    return out


def phase_ipc_example(batch="batch_013_405b", trace="clnode208/208_1e", k=2, window=61, thr=0.70):
    tdir = ROOT / "data/raw/fulltrace" / batch / trace
    meta = json.loads((tdir / "trace_meta.json").read_text())
    cmeta = json.loads((tdir / "collector_meta.json").read_text())
    p = [q for q in json.loads((tdir / "prompt_log.json").read_text()) if q["prompt_index"] == k][0]
    d = pd.read_csv(tdir / "perf_stat.csv")
    t = d.t_s.to_numpy() + (cmeta["t0_ns"] - meta["t_trace_start_ns"]) / 1e9
    s = (p["t_request_start_ns"] - meta["t_trace_start_ns"]) / 1e9
    e = (p["t_request_end_ns"] - meta["t_trace_start_ns"]) / 1e9
    m = (t >= s) & (t < e)
    ipc = (d.instructions.rolling(window, center=True, min_periods=1).sum()
           / d.cycles.rolling(window, center=True, min_periods=1).sum()).to_numpy()[m]
    thr_cycles = d["core_power.throttle"].to_numpy()[m]
    x = t[m] - s
    row = pd.read_csv(FEAT / batch / "phases/prompts.csv").query(
        "run_label == @meta['run_label'] and prompt_index == @k").iloc[0]
    a, b = row.pp_start_s, row.pp_start_s + row.pp_duration_s
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(9.4, 3.4), sharex=True, layout="constrained",
                                 gridspec_kw=dict(height_ratios=[1.3, 1]))
    for axis in (ax, bx):
        axis.axvspan(a, b, color="0.9", zorder=0, lw=0)
    ax.plot(x, ipc, color="black", lw=1)
    ax.axhline(thr, color="0.5", lw=0.8, ls=(0, (3, 3)))
    ax.text(x[-1], thr + .05, f"threshold {thr:g}", ha="right", va="bottom", fontsize=8, color="0.4")
    ax.text((a + b) / 2, 1.55, "prompt processing", ha="center", fontsize=9)
    ax.text((b + x[-1]) / 2, 1.55, "output generation", ha="center", fontsize=9)
    ax.set(ylim=(0, 1.75), ylabel="IPC (smoothed)", xlim=(0, x[-1]))
    bx.plot(x, thr_cycles / 1e6, color="0.35", lw=0.5)
    bx.set(ylabel="throttled cycles\nper sample (millions)", xlabel="seconds since the request was sent")
    save(fig, "phase_ipc_example.pdf")
    return dict(trace=meta["run_label"], prompt=k + 1, reading_s=round(b - a, 1), total_s=round(x[-1], 1))


def mp_expected():
    r = pd.read_csv(PRIM / "all_results.csv")
    mp = r[r.comparison.ne("E vs N")].copy()
    mp["key"] = mp.dataset.map(ORDER.index)
    mp = mp.sort_values(["key", "comparison"], ascending=[True, False])
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.8), sharey=True, layout="constrained")
    for ax, f in zip(axes, FEATURES):
        rows = mp[mp.outcome.eq(f)]
        y = np.arange(len(rows))[::-1]
        ax.axvline(0, color="0.8", lw=0.8)
        for yi, row in zip(y, rows.itertuples(index=False)):
            if np.isfinite(row.expected_low):
                ax.fill_betweenx([yi - .3, yi + .3], row.expected_low, row.expected_high, color="0.8", lw=0)
            hollow = row.compatible_with_length is False or str(row.compatible_with_length) == "False"
            bars(ax, [row.pct_gap], [row.pct_low], [row.pct_high], [yi], fmt="o", color="black",
                 mfc="white" if hollow else "black")
        ax.set(yticks=y, yticklabels=[f"{NICE[r.dataset]}, {r.comparison}" for r in rows.itertuples()],
               title=f, xlabel="Difference (%)")
        ax.title.set_size(9)
    save(fig, "res_mp_expected.pdf")


if __name__ == "__main__":
    en_forest()
    phase_forest()
    print(phase_machines())
    print(phase_ipc_example())
    mp_expected()
