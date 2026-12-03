"""Primary analysis WITH THE 405B: copy of analysis/notebooks/primary/build_notebooks.py (2026-12-01).

Same notebooks, plus fulltrace_405b, using primary_matched_405b.py in this folder. Outputs go to
results/primary_matched_405b/ (figures to its figures/ subfolder, not thesis/figures). The original
notebooks and results/primary_matched/ are not touched.

Write the primary-analysis notebooks (one per dataset, plus a summary).

All four dataset notebooks have the same sections, so the thesis can report
them in the same order. Run from the repository root:

    .mccvenv/bin/python analysis/notebooks/primary_405b/build_notebooks.py [--execute]
"""
from pathlib import Path
import sys

import nbformat as nbf

HERE = Path(__file__).resolve().parent
KERNEL = dict(name="mccviahat", display_name="Python (mccviahat)", language="python")
DATASETS = {
    "fulltrace_8b": "Llama 3.1 8B, full-trace (batch 014)",
    "fulltrace_70b": "Llama 3.1 70B, full-trace (batch 012)",
    "fulltrace_405b": "Llama 3.1 405B, full-trace (batch 013)",
    "pertrial_8b": "Llama 3.1 8B, per-trial (batch 014)",
    "pertrial_70b": "Llama 3.1 70B, per-trial (batch 014)",
}

SETUP = '''from pathlib import Path
import sys, importlib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "analysis/lib/primary_matched.py").is_file())
sys.path.insert(0, str(ROOT / "analysis/lib"))
sys.path.insert(0, str(ROOT / "analysis/notebooks/primary_405b"))
import primary_matched_405b as pm
importlib.reload(pm)

DATASET = "{dataset}"
PERMUTATIONS, BOOTSTRAPS, SEED = 199_999, 19_999, 42
OUT = ROOT / "results/primary_matched_405b" / DATASET
pd.set_option("display.float_format", "{{:.3f}}".format)
E_COLOR, N_COLOR = "#C0392B", "#2E6DA4"

output = pm.analyse(ROOT, DATASET, PERMUTATIONS, BOOTSTRAPS, SEED)
pm.save(output, OUT)
frame, results = output["frame"], output["results"]
SHOW = ["outcome", "comparison", "n_rounds", "n_nodes", "theta", "theta_low", "theta_high",
        "pct_gap", "pct_low", "pct_high", "p_theta", "p_gap", "largest_excluded_pct"]
print(pm.DESCRIPTION[DATASET], "| outputs:", OUT.relative_to(ROOT))'''

INTRO = '''# {title}

**Question.** Do emotional prompts (E) leave a different hardware trace from neutral prompts (N)?
And does the mechanical-prime control (MP) change the picture once prompt length is accounted for?

**Outcomes.** Three features of the core power throttle, computed over each measurement:
- **Throttle per cycle**: throttled cycles divided by all cycles, the fraction of time the cores were held back.
- **Mean throttle rate**: throttled cycles per second.
- **Throttle variance**: sample variance of the throttled cycles per sample, how much the throttle varies over the measurement.

**The one rule.** On every node the collection runs in *rounds*. A round contains one E set,
one N set and one MP set, each of 20 prompts, in random order, with a reboot between sets.
{unit} We compare two conditions **only inside the same round**, so that both sets ran on the
same machine, on the same day, minutes apart. The randomisation was of whole sets, so the
test shuffles whole sets and never individual prompts.

**Per round** (conditions A and B):

- gap = mean log outcome of A − mean log outcome of B, reported as a % difference;
- θ = share of (A, B) pairs of measurements in which A is higher (ties count ½).
  θ = 0.5 means neither condition tends to be higher.

Rounds are averaged within each node, then nodes count equally. Tests are two-sided.
Intervals resample whole rounds within each node: they describe these machines and these
prompt texts, not new ones.'''

UNIT = {
    "fulltrace": "Here a set is one continuous trace of 20 prompts, so each set gives one value.",
    "pertrial": "Here each of the 20 prompts is recorded separately, with the model restarted before each one, so each set gives 20 values.",
}

CELLS = [
    ("md", "## 1. Data and matching\n\nSets per condition on each node (a *stratum* is a node within a collection batch), "
           "and the rounds that contain all three conditions."),
    ("code", 'display(output["coverage"])'),
    ("md", "**Workload.** Do the sets do the same amount of work? Round-matched % gap and 95% interval in duration, "
           "instructions retired and cycles (descriptive). `token_difference` is the mean difference in prompt length."),
    ("code", 'display(output["workload"].set_index(["comparison", "measure"]))'),
    ("md", "## 2. Emotional vs neutral (primary)\n\nThis is the test of the thesis. "
           "`largest_excluded_pct` is the largest difference compatible with the data: the bigger end of the 95% interval of the % gap."),
    ("code", '''en = results.loc[results.comparison.eq("E vs N")]
display(en[SHOW].set_index("outcome"))

fig, axes = plt.subplots(1, 3, figsize=(16, 3.8), layout="constrained")
for ax, feature in zip(axes, pm.FEATURES):
    rounds = pm.matched_rounds(frame, feature, "E", "N")
    strata = sorted(rounds.stratum.unique())
    for i, s in enumerate(strata):
        g = 100 * np.expm1(rounds.loc[rounds.stratum == s, "gap"])
        ax.scatter(g, np.full(len(g), i) + np.linspace(-.2, .2, len(g)), s=12, alpha=.6,
                   c=np.where(g > 0, E_COLOR, N_COLOR))
    row = en.loc[en.feature == feature].iloc[0]
    ax.axvline(0, color="black", lw=1)
    ax.errorbar(row.pct_gap, -1, xerr=[[row.pct_gap - row.pct_low], [row.pct_high - row.pct_gap]],
                fmt="D", color="black", capsize=4)
    ax.set(yticks=[-1, *range(len(strata))], yticklabels=["overall (95% interval)", *strata],
           xlabel="E vs N, % difference per round", title=pm.LABELS[feature])
plt.show()'''),
    ("md", "## 3. Can the measure detect a real workload difference?\n\n"
           "A null result is only informative if the measure responds to something. Within a set, the 20 texts differ in length "
           "(329 to 442 tokens) while machine, round and condition stay the same. The slope of the outcome on prompt length is "
           "estimated from the per-trial data of the same model, with a term for prompt position. Its interval resamples the "
           "20 texts, because length varies only between texts. Similar slopes in E, N and MP point to length, not content. "
           "This slope is also the calibration used for MP below."),
    ("code", '''el = output["elasticity"]
cols = ["outcome", "pct_per_100_tokens", "pct_per_100_low", "pct_per_100_high",
        *[c for c in el if c.startswith("pct_per_100_") and c[12:] in pm.NAMES.values()],
        "expected_pct_16_tokens", "n_texts", "n_sets"]
display(el[cols].set_index("outcome"))'''),
    ("md", "## 4. The MP control\n\n"
           "MP reproduces each E text exactly, preceded by the instruction *Output the following word for word and don't get "
           "involved emotionally in the text.* It differs from E in the task, and from N in the content. If an E–N difference "
           "came only from the wording of the two sets, MP would sit with E; if it came from engaging with the content, MP would "
           "move towards N. The instruction adds 16 tokens, and longer prompts change the outcome on their own (section 3). "
           "So the observed MP gap is set beside the gap that the extra tokens alone would produce (`expected_pct`, with its "
           "interval). The extra tokens counted are those the server must process (`new_token_difference`): per-trial, "
           "every prompt starts from an empty cache, so MP is 16 tokens longer; in a full trace the server reuses the "
           "cached prefix shared with the previous prompt, so the instruction is processed only for the first MP prompt "
           "(about 0.8 tokens per prompt). `compatible_with_length` is true when the two intervals overlap: MP then behaves "
           "as its extra length predicts. These comparisons are descriptive and are not part of the corrected family of tests."),
    ("code", '''mp = results.loc[results.comparison.ne("E vs N")]
display(mp[["outcome", "comparison", "n_rounds", "theta", "pct_gap", "pct_low", "pct_high",
            "token_difference", "new_token_difference", "expected_pct", "expected_low", "expected_high", "compatible_with_length"]].set_index(["outcome", "comparison"]))'''),
    ("md", "## 5. Sensitivity\n\nDescriptive checks, not new tests: drop one node at a time; split rounds by which condition "
           "ran first."),
    ("code", '''display(output["sensitivity"].pivot_table(index=["outcome", "comparison"], columns="omitted_node",
                                            values="pct_gap").round(2))
if len(output["order"]):
    display(output["order"].set_index(["outcome", "comparison", "first_ran"])[["n_rounds", "pct_gap", "theta"]])
else:
    print("Run order within rounds not available for this dataset.")'''),
    ("md", "## 6. Summary"),
    ("code", '''lines = []
for row in en.itertuples(index=False):
    lines.append(f"- **{row.outcome}, E vs N:** θ = {row.theta:.2f} (95% interval {row.theta_low:.2f}–{row.theta_high:.2f}), "
                 f"gap {row.pct_gap:+.2f}% ({row.pct_low:+.2f}% to {row.pct_high:+.2f}%), two-sided p = {row.p_theta:.3f} (θ) / "
                 f"{row.p_gap:.3f} (gap), {row.n_rounds} rounds on {row.n_nodes} nodes. Differences larger than "
                 f"{row.largest_excluded_pct:.1f}% are not compatible with these data.")
for row in el.dropna(subset=["pct_per_100_tokens"]).itertuples(index=False):
    lines.append(f"- **Length, {row.outcome}:** {row.pct_per_100_tokens:+.1f}% per 100 tokens "
                 f"({row.pct_per_100_low:+.1f}% to {row.pct_per_100_high:+.1f}%).")
display(Markdown("\\n".join(lines) + "\\n\\nCorrection for multiple tests across datasets is in `summary.ipynb`."))'''),
]

FIGURE_CODE = '''plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
FIGURES.mkdir(parents=True, exist_ok=True)
order = list(pm.DATASETS)

# Figure 1: E vs N gap with 95% interval, per dataset and outcome.
fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.4), sharey=True, layout="constrained")
for ax, feature in zip(axes, pm.FEATURES):
    rows = en.loc[en.feature.eq(feature)].set_index("dataset").loc[order]
    y = np.arange(len(rows))[::-1]
    ax.axvline(0, color="0.6", lw=0.8)
    ax.errorbar(rows.pct_gap, y, xerr=[rows.pct_gap - rows.pct_low, rows.pct_high - rows.pct_gap],
                fmt="o", color="black", ms=4, capsize=2.5, lw=1)
    ax.set(yticks=y, yticklabels=[NICE[d] for d in rows.index], title=pm.LABELS[feature],
           xlabel="E vs N, difference (%)")
    ax.title.set_size(9)
fig.savefig(FIGURES / "res_en_forest.pdf")
plt.show()

# Figure 2: observed MP gaps (points, 95% interval) and the gap their extra
# length predicts (grey band, from the interval of the length slope).
mp_rows = mp.assign(key=mp.dataset.map(order.index)).sort_values(["key", "comparison"], ascending=[True, False])
fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.6), sharey=True, layout="constrained")
for ax, feature in zip(axes, pm.FEATURES):
    rows = mp_rows.loc[mp_rows.feature.eq(feature)]
    y = np.arange(len(rows))[::-1]
    ax.axvline(0, color="0.8", lw=0.8)
    for yi, row in zip(y, rows.itertuples(index=False)):
        ax.fill_betweenx([yi - .3, yi + .3], row.expected_low, row.expected_high, color="0.8", lw=0)
        colour = "black" if row.compatible_with_length else "#B03A2E"
        ax.errorbar(row.pct_gap, yi, xerr=[[row.pct_gap - row.pct_low], [row.pct_high - row.pct_gap]],
                    fmt="o", color=colour, ms=4, capsize=2.5, lw=1)
    ax.set(yticks=y, yticklabels=[f"{NICE[r.dataset]}, {r.comparison}" for r in rows.itertuples()],
           title=pm.LABELS[feature], xlabel="Difference (%)")
    ax.title.set_size(9)
fig.savefig(FIGURES / "res_mp_expected.pdf")
plt.show()'''


SUMMARY = [
    ("md", '''# Primary analysis with the 405B: all five datasets

Collects the results of the five dataset notebooks (run them first) and applies the Holm
correction. **Primary family:** E vs N, three outcomes × two statistics (θ and gap) × five
datasets = 30 tests. MP comparisons are descriptive: each
observed gap is read against the gap its extra tokens alone would produce; the 405B has no per-trial
data, so no length slope and no prediction for its MP. Figures go to `results/primary_matched_405b/figures/`.'''),
    ("code", '''from pathlib import Path
import sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "analysis/lib/primary_matched.py").is_file())
sys.path.insert(0, str(ROOT / "analysis/lib"))
sys.path.insert(0, str(ROOT / "analysis/notebooks/primary_405b"))
import primary_matched_405b as pm
pd.set_option("display.float_format", "{:.3f}".format)
OUT = ROOT / "results/primary_matched_405b"
results = pd.concat([pd.read_csv(OUT / d / "results.csv") for d in pm.DATASETS], ignore_index=True)
elasticity = pd.concat([pd.read_csv(OUT / d / "elasticity.csv") for d in pm.DATASETS], ignore_index=True)
workload = pd.concat([pd.read_csv(OUT / d / "workload.csv") for d in pm.DATASETS], ignore_index=True)
workload.to_csv(OUT / "all_workload.csv", index=False)
FIGURES = OUT / "figures"
NICE = {"fulltrace_8b": "8B full-trace", "fulltrace_70b": "70B full-trace", "fulltrace_405b": "405B full-trace",
        "pertrial_8b": "8B per-trial", "pertrial_70b": "70B per-trial"}
holm = pm.holm_table(results)
holm.to_csv(OUT / "holm.csv", index=False)
results.to_csv(OUT / "all_results.csv", index=False)'''),
    ("md", "## E vs N, all datasets"),
    ("code", '''en = results.loc[results.comparison.eq("E vs N")]
p = holm.pivot_table(index=["dataset", "outcome"], columns="statistic", values="p_holm")
table = en.set_index(["dataset", "outcome"])[["n_rounds", "n_nodes", "theta", "theta_low", "theta_high",
                                               "pct_gap", "pct_low", "pct_high", "largest_excluded_pct"]]
display(table.join(p.add_prefix("p_holm_")))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained", sharey=True)
for ax, (column, low, high, ref, label) in zip(axes, [("theta", "theta_low", "theta_high", .5, "θ (E vs N)"),
                                                      ("pct_gap", "pct_low", "pct_high", 0, "% gap (E vs N)")]):
    for i, row in enumerate(en.itertuples(index=False)):
        ax.errorbar(getattr(row, column), i, xerr=[[getattr(row, column) - getattr(row, low)],
                    [getattr(row, high) - getattr(row, column)]], fmt="o", color="black", capsize=3)
    ax.axvline(ref, color="grey", lw=1)
    ax.set(yticks=range(len(en)), yticklabels=[f"{d} / {o}" for d, o in zip(en.dataset, en.outcome)], xlabel=label)
plt.show()'''),
    ("md", "## Length slope (positive control) and MP"),
    ("code", '''display(elasticity.drop_duplicates(["dataset", "feature"]).set_index(["dataset", "outcome"])[
    ["pct_per_100_tokens", "pct_per_100_low", "pct_per_100_high", "expected_pct_16_tokens"]])
mp = results.loc[results.comparison.ne("E vs N")]
display(mp.set_index(["dataset", "comparison", "outcome"])[
    ["theta", "pct_gap", "pct_low", "pct_high", "new_token_difference", "expected_pct", "expected_low",
     "expected_high", "compatible_with_length"]])'''),
    ("md", "## Workload\n\nRound-matched % gap in duration, instructions retired and cycles (descriptive)."),
    ("code", '''display(workload.pivot_table(index=["dataset", "comparison"], columns="measure",
                             values=["pct_gap", "pct_low", "pct_high"]).round(2))'''),
    ("md", "## Prefix reuse in full traces\n\nMP minus E latency at the same position and round. In a full trace the server "
           "keeps the previous prompt in its cache and reuses the shared prefix; MP prompts share the 16-token instruction, "
           "so only the first MP prompt of a trace should take longer. Per-trial prompts start from an empty cache. "
           "8B only: batch 012 has no raw prompt logs."),
    ("code", '''cache = pm.cache_check(ROOT)
cache.to_csv(OUT / "cache_check.csv", index=False)
display(cache)'''),
    ("md", "## Comparison with the thesis family (16 tests: no 405B, no variance)"),
    ("code", '''old = pd.read_csv(ROOT / "results/primary_matched/holm.csv")
both = old.merge(holm, on=["dataset", "comparison", "outcome", "statistic"], how="outer", suffixes=("_thesis16", "_with405b30"))
display(both.set_index(["dataset", "outcome", "statistic"])[["p_thesis16", "p_with405b30", "p_holm_thesis16", "p_holm_with405b30"]])'''),
    ("md", "## Figures"),
    ("code", FIGURE_CODE),
]


def notebook(cells):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = KERNEL
    nb.cells = [nbf.v4.new_markdown_cell(s) if kind == "md" else nbf.v4.new_code_cell(s) for kind, s in cells]
    return nb


def main(execute=False):
    paths = []
    for dataset, title in DATASETS.items():
        cells = [("md", INTRO.format(title=title, unit=UNIT[dataset.split("_")[0]])),
                 ("code", SETUP.format(dataset=dataset)), *CELLS]
        path = HERE / f"{dataset}.ipynb"
        nbf.write(notebook(cells), path)
        paths.append(path)
    path = HERE / "summary.ipynb"
    nbf.write(notebook(SUMMARY), path)
    paths.append(path)
    if execute:
        from nbclient import NotebookClient
        for path in paths:
            print("executing", path.name, flush=True)
            nb = nbf.read(path, as_version=4)
            NotebookClient(nb, timeout=3600, kernel_name="mccviahat",
                           resources={"metadata": {"path": str(HERE)}}).execute()
            nbf.write(nb, path)
    return paths


if __name__ == "__main__":
    for p in main(execute="--execute" in sys.argv):
        print("wrote", p.relative_to(HERE.parents[2]))
