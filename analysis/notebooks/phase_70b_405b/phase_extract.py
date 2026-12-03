#!/usr/bin/env python3
"""Split every prompt of the 8B (batch 014), 70B (batch 012) and 405B (batch 013) full traces into
prompt processing (prefill) and output generation (decode), following the method of
Prof. Wolfson's 1 Dec 2026 report (section 5):

- prompt window: request start/end from prompt_log.json, converted to perf's clock
  (perf t_s counts from collector t0; prompt times from trace start);
- instructions per cycle: instructions / cycles per sample (summed over cores by perf),
  smoothed over 41 samples (70B), 61 samples (405B) or 11 samples (8B; not given in the report), centred;
- boundary: prompt processing is the LONGEST unbroken stretch of smoothed IPC above
  0.85 (70B, 8B) or 0.7 (405B) inside the prompt window; output generation is every sample
  after that stretch up to the end of the window;
- prompt 1 (prompt_index 0) is left out: perf starts about 2 s after it is sent.

For each prompt and phase the three primary throttle features are computed, with the
same definitions as the whole-trace extractor (scripts/run/extract_features_fulltrace.py):
  per_cycle = sum(throttled cycles) / sum(cycles)
  mean_rate = sum(throttled cycles) / phase duration (s)
  variance  = sample variance (ddof 1) of the per-sample throttled cycles
A trace's value is the mean over prompts 2-20 (19 prompts), as in the report.

Writes, per batch, under data/features/fulltrace/<batch>/phases/:
  prompts.csv  one row per prompt (all 20, with an `included` flag) and per-prompt features
  traces.csv   one row per trace: phase features averaged over prompts 2-20
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
BATCHES = {
    "batch_012_70b": dict(window=41, threshold=0.85),
    "batch_013_405b": dict(window=61, threshold=0.70),
    # 8B (added 2026-12-01): prompt processing lasts only ~1 s (~140 samples at ~7 ms), so a
    # shorter smoothing window (11 samples, ~0.08 s); IPC ~1.3 while reading, 0.4-0.8 while generating.
    "batch_014_8b_fulltrace": dict(window=11, threshold=0.85),
}
THROTTLE = "core_power.throttle"


def longest_run(mask):
    """(start, stop) indices of the longest run of True in mask (stop exclusive), and the
    number of separate runs at least `min_len` long is reported separately."""
    if not mask.any():
        return None
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    k = int(np.argmax(stops - starts))
    return starts[k], stops[k], starts, stops


def features(x, t, dt):
    thr, cyc = x[THROTTLE], x["cycles"]
    dur = float(t[-1] - t[0] + dt) if len(t) else np.nan
    return dict(per_cycle=thr.sum() / cyc.sum(), mean_rate=thr.sum() / dur,
                variance=float(np.var(thr, ddof=1)) if len(thr) > 1 else np.nan,
                duration_s=dur, n_samples=len(thr), ipc=x["instructions"].sum() / cyc.sum(),
                instructions=x["instructions"].sum(), cycles=cyc.sum())


def one_trace(args):
    tdir, window, threshold = args
    tdir = Path(tdir)
    meta = json.loads((tdir / "trace_meta.json").read_text())
    cmeta = json.loads((tdir / "collector_meta.json").read_text())
    log = json.loads((tdir / "prompt_log.json").read_text())
    d = pd.read_csv(tdir / "perf_stat.csv")
    t = d.t_s.to_numpy() + (cmeta["t0_ns"] - meta["t_trace_start_ns"]) / 1e9
    dt = float(np.median(np.diff(d.t_s.to_numpy())))
    ins = d.instructions.rolling(window, center=True, min_periods=1).sum()
    cyc = d.cycles.rolling(window, center=True, min_periods=1).sum()
    ipc_s = (ins / cyc).to_numpy()
    cols = {c: d[c].to_numpy(float) for c in (THROTTLE, "cycles", "instructions")}
    rows = []
    for p in sorted(log, key=lambda q: q["prompt_index"]):
        s = (p["t_request_start_ns"] - meta["t_trace_start_ns"]) / 1e9
        e = (p["t_request_end_ns"] - meta["t_trace_start_ns"]) / 1e9
        idx = np.flatnonzero((t >= s) & (t < e))
        row = dict(run_label=meta["run_label"], condition=meta["label"], prompt_index=p["prompt_index"],
                   included=p["prompt_index"] != 0, ok=p["ok"], window_s=e - s,
                   first_sample_delay_s=(t[idx[0]] - s) if len(idx) else np.nan, sample_dt_s=dt)
        if len(idx) < 10:
            rows.append(row)
            continue
        mask = ipc_s[idx] > threshold
        lr = longest_run(mask)
        if lr is None:
            rows.append(row)
            continue
        _, _, starts, stops = lr
        # stretch lengths in real time (perf samples more sparsely while reading the prompt, so
        # sample counts x median spacing would understate them); the longest in time is reading
        tw = t[idx]
        lengths_s = tw[stops - 1] - tw[starts] + dt
        k = int(np.argmax(lengths_s))
        a, b = starts[k], stops[k]
        row.update(n_stretches=len(starts), n_stretches_over_1s=int((lengths_s >= 1).sum()),
                   second_longest_s=float(np.sort(lengths_s)[-2]) if len(starts) > 1 else 0.0,
                   pp_start_s=t[idx[a]] - s, og_end_gap_s=e - t[idx[-1]])
        # time the raw (unsmoothed) IPC takes to cross between levels at the boundary
        pp, og = idx[a:b], idx[b:]
        for name, sel in (("pp", pp), ("og", og)):
            if len(sel) < 2:
                continue
            x = {c: v[sel] for c, v in cols.items()}
            for k, v in features(x, t[sel], dt).items():
                row[f"{name}_{k}"] = v
        x = {c: v[idx] for c, v in cols.items()}
        for k, v in features(x, t[idx], dt).items():
            row[f"whole_{k}"] = v
        rows.append(row)
    return rows


def run(batch, workers=6):
    cfg = BATCHES[batch]
    traces = sorted((ROOT / "data/raw/fulltrace" / batch).glob("clnode*/*_*/"))
    traces = [t for t in traces if (t / "perf_stat.csv").exists()]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for rs in pool.map(one_trace, [(str(t), cfg["window"], cfg["threshold"]) for t in traces])
                for r in rs]
    prompts = pd.DataFrame(rows)
    out = ROOT / "data/features/fulltrace" / batch / "phases"
    out.mkdir(parents=True, exist_ok=True)
    prompts.to_csv(out / "prompts.csv", index=False)
    inc = prompts.loc[prompts.included]
    feats = [c for c in inc.columns if c.split("_", 1)[0] in ("pp", "og", "whole")]
    traces_df = inc.groupby(["run_label", "condition"], as_index=False)[feats].mean()
    traces_df["n_prompts"] = inc.groupby(["run_label", "condition"]).size().to_numpy()
    traces_df.to_csv(out / "traces.csv", index=False)
    (out / "README.md").write_text(
        f"Phase split of {batch}, made by analysis/notebooks/phase_70b_405b/phase_extract.py "
        f"(IPC smoothed over {cfg['window']} samples, threshold {cfg['threshold']}, longest stretch = prompt "
        f"processing, the rest of the prompt window = output generation; prompt 1 excluded from traces.csv). "
        f"Method from Prof. Wolfson's 1 Dec 2026 report, section 5.\n")
    print(batch, len(traces), "traces,", len(prompts), "prompt rows ->", out)
    return prompts, traces_df


if __name__ == "__main__":
    for b in (sys.argv[1:] or BATCHES):
        run(b)
