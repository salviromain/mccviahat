#!/usr/bin/env python3
"""E vs N (and the MP comparisons) per phase, 8B, 70B and 405B full traces, in the thesis framework.

Inputs: data/features/fulltrace/<batch>/phases/traces.csv (phase_extract.py) merged onto the
verified whole-trace frames of analysis/notebooks/primary_405b/primary_matched_405b.load(), so the
matching rule, rounds, strata and statistics are exactly those of the whole-recording analysis:
gap = machine-balanced mean log ratio within rounds (reported as %), theta = machine-balanced share of
rounds with A > B, two-sided whole-set sign-flip tests, 95% intervals resampling rounds within machines.

Holm: (a) holm.csv, the 36 phase tests (E vs N, 3 features x 2 phases x 3 datasets x gap/theta);
(b) holm_all.csv, ONE family of 66 = the 30 whole-recording E vs N tests of
results/primary_matched_405b/holm.csv + these 36. (b) is the family to report.
MP comparisons are descriptive (no length adjustment is possible here: no 405B per-trial data, and
in full traces MP's instruction is reused from the cache so its prompt-processing work matches E).
Outputs: results/phase_70b_405b/{results,holm,leave_one_node_out}.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "analysis/lib"), str(ROOT / "analysis/notebooks/primary_405b")]
import primary_matched_405b as pm  # noqa: E402

DATASETS = {"fulltrace_8b": "batch_014_8b_fulltrace", "fulltrace_70b": "batch_012_70b",
            "fulltrace_405b": "batch_013_405b"}
PHASES = {"pp": "Prompt processing", "og": "Output generation"}
FEAT = {pm.PER_CYCLE: "per_cycle", pm.MEAN_RATE: "mean_rate", pm.VARIANCE: "variance"}
OUT = ROOT / "results/phase_70b_405b"


def phase_frame(dataset, phase):
    frame = pm.load(ROOT, dataset)
    ph = pd.read_csv(ROOT / "data/features/fulltrace" / DATASETS[dataset] / "phases/traces.csv")
    if set(ph.run_label) != set(frame.run_label) or not ph.n_prompts.eq(19).all():
        raise ValueError(f"{dataset}: phase traces do not match the whole-trace frame")
    ph = ph.set_index("run_label")
    if not (ph.loc[frame.run_label, "condition"].to_numpy() == frame.condition.to_numpy()).all():
        raise ValueError("condition mismatch")
    frame = frame.copy()
    for col, name in FEAT.items():
        frame[col] = ph.loc[frame.run_label, f"{phase}_{name}"].to_numpy(float)
    if not (np.isfinite(frame[list(FEAT)].to_numpy()).all() and (frame[list(FEAT)] > 0).all().all()):
        raise ValueError("phase features must be finite and positive")
    return frame


def main(permutations=199999, bootstraps=19999, seed=42):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, lono = [], []
    for dataset in DATASETS:
        for phase, phase_name in PHASES.items():
            frame = phase_frame(dataset, phase)
            for first, second in pm.COMPARISONS:
                for feature in FEAT:
                    r = pm.compare(frame, feature, first, second, None, permutations, bootstraps, seed)
                    rows.append(dict(dataset=dataset, phase=phase_name, **r))
                    if (first, second) == ("E", "N"):
                        lono.append(pm.leave_one_node_out(frame, feature, first, second)
                                    .assign(dataset=dataset, phase=phase_name))
            print("done", dataset, phase, flush=True)
    results = pd.DataFrame(rows)
    long = []
    for r in results.loc[results.comparison.eq("E vs N")].to_dict("records"):
        for stat in ("gap", "theta"):
            long.append(dict(dataset=r["dataset"], phase=r["phase"], outcome=r["outcome"], statistic=stat,
                             p=r[f"p_{stat}"]))
    holm = pd.DataFrame(long)
    holm["p_holm"] = multipletests(holm.p, method="holm")[1]
    whole = pd.read_csv(ROOT / "results/primary_matched_405b/holm.csv")
    if len(whole) != 30 or not whole.comparison.eq("E vs N").all():
        raise ValueError("expected the 30 whole-recording E vs N tests")
    combined = pd.concat([whole.assign(phase="Whole recording")[["dataset", "phase", "outcome", "statistic", "p"]],
                          holm[["dataset", "phase", "outcome", "statistic", "p"]]], ignore_index=True)
    combined["p_holm"] = multipletests(combined.p, method="holm")[1]
    combined.to_csv(OUT / "holm_all.csv", index=False)
    results.to_csv(OUT / "results.csv", index=False)
    holm.to_csv(OUT / "holm.csv", index=False)
    pd.concat(lono).to_csv(OUT / "leave_one_node_out.csv", index=False)
    return results, holm


if __name__ == "__main__":
    results, holm = main()
    pd.set_option("display.width", 200)
    cols = ["dataset", "phase", "comparison", "outcome", "n_rounds", "pct_gap", "pct_low", "pct_high",
            "theta", "p_gap", "p_theta"]
    print(results[cols].round(3).to_string(index=False))
    print(pd.read_csv(OUT / "holm_all.csv").round(4).to_string(index=False))
