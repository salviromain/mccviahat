"""Fresh 8B fulltrace cohorts: validated inputs and scalable rank permutations.

Historical loaders and the shared mixed-model implementation are unchanged.
"""
import hashlib
import json
from math import comb, lcm
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from fulltrace_matched import (
    SPECS, display_effect, theta_bootstrap, theta_estimates,
    analyze as analyze_matched, block_summary as summarize_matched,
)

BATCHES = ("batch_013_8b_fulltrace", "batch_014_8b_fulltrace")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _snapshot_013(root):
    """Extract the small batch once, with the same original feature functions."""
    sys.path.insert(0, str(root / "scripts/run"))
    from extract_batch014_features import discover, extract_one
    from check_trace import check

    batch = BATCHES[0]
    out = root / "data/features/fulltrace" / batch / "notebook_snapshot"
    if out.exists():
        return out
    jobs, excluded, contexts = discover(root, "fulltrace", batch, "8b")
    rows, inputs = [], []
    for job in jobs:
        run = Path(job["path"])
        report = run / "check_trace_report.json"
        if not report.exists() or json.loads(report.read_text()).get("status") != "PASS":
            excluded.append(dict(batch=batch, run_label=run.name, reason="no supplied PASS report"))
            continue
        status, notes = check(run)
        if status != "PASS":
            excluded.append(dict(batch=batch, run_label=run.name, reason=f"local validation {status}", notes=notes))
            continue
        item = extract_one(job)
        if item["status"] != "ok":
            raise ValueError(f"Extraction failed: {item}")
        item["inputs"][str(report.relative_to(root))] = dict(sha256=sha(report))
        rows.append(item.pop("row"))
        inputs.append(item)
    if not rows:
        raise ValueError("No validated batch 013 traces")
    frame = pd.DataFrame(rows).sort_values(["node", "round", "condition"])
    # Verify every frozen input again before writing this new snapshot.
    for item in inputs:
        for name, record in item["inputs"].items():
            if sha(root / name) != record["sha256"]:
                raise ValueError(f"Input changed during extraction: {name}")
    out.mkdir(parents=True, exist_ok=False)
    (out / "extraction_code").mkdir()
    for name in ("extract_features_fulltrace.py", "extract_batch014_features.py", "check_trace.py"):
        (out / "extraction_code" / name).write_bytes((root / "scripts/run" / name).read_bytes())
    frame.to_csv(out / "all_whole.csv", index=False)
    (out / "input_manifest.jsonl").write_text("".join(json.dumps(i) + "\n" for i in inputs))
    manifest = dict(batch=batch, model_size="8b", collection_mode="fulltrace",
                    policy="Complete 20-prompt traces with supplied PASS and local PASS; incomplete rounds allowed",
                    source_contexts=contexts, excluded=excluded, n_rows=len(frame),
                    feature_sha256=sha(out / "all_whole.csv"),
                    extractor_sha256={name: sha(out / "extraction_code" / name) for name in
                                      ("extract_features_fulltrace.py", "extract_batch014_features.py", "check_trace.py")})
    (out / "extraction_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return out


def prepare_8b(root, timezone="America/Chicago", features=None, conditions=("emotional", "neutral"),
               batches=BATCHES):
    """Verify snapshots; match E/N within node and collection batch.

    Calendar dates are retained on recording rows for provenance only.
    `conditions` selects which recordings are returned (default E and N, as
    before); pass ("emotional", "neutral", "mechanicalprime") to keep MP.
    `batches` selects which collection batches are read (default both, as
    before); pass ("batch_014_8b_fulltrace",) to read batch 014 only.
    """
    if not batches or set(batches) - set(BATCHES):
        raise ValueError("Select known batches")
    root = Path(root)
    specs = [s for s in SPECS if features is None or s[0] in features]
    if not specs or (features is not None and set(features) != {s[0] for s in specs}):
        raise ValueError("Select known features")
    sources, prompt_rows, frames, excluded = {}, [], [], []

    def verify(path, expected=None):
        path = Path(path)
        digest = sha(path)
        if expected is not None and digest != expected:
            raise ValueError(f"Input hash mismatch: {path}")
        relative = str(path.relative_to(root))
        if relative in sources and sources[relative] != digest:
            raise ValueError(f"Input changed while loading: {path}")
        sources[relative] = digest

    for batch in [b for b in BATCHES if b in batches]:
        path = (_snapshot_013(root) if batch == BATCHES[0]
                else root / "data/features/fulltrace" / BATCHES[1] / "final_complete")
        base = root / "data/features/fulltrace" / batch
        manifest_path = path / "extraction_manifest.json" if batch == BATCHES[0] else base / "extraction_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        verify(manifest_path)
        if batch == BATCHES[1]:
            final_path = path / "finalization_manifest.json"
            final = json.loads(final_path.read_text())
            verify(final_path)
            verify(manifest_path, final["source_extraction_manifest_sha256"])
            verify(root / final["source_feature_csv"], final["source_feature_sha256"])
            for item in final["run_evidence"]:
                verify(root / item["path"], item["sha256"])
            excluded.extend(final["excluded_runs"])
            verify(path / "validated_runs.csv")
        else:
            excluded.extend(manifest["excluded"])
        verify(path / "all_whole.csv", manifest.get("feature_sha256"))
        verify(path / "input_manifest.jsonl")
        input_records = [json.loads(line) for line in (path / "input_manifest.jsonl").read_text().splitlines()]
        for item in input_records:
            if item["status"] != "ok":
                raise ValueError("Unsuccessful source in feature snapshot")
            for name, record in item["inputs"].items():
                verify(root / name, record["sha256"])
        for context in manifest["source_contexts"]:
            for item in context["context_inputs"]:
                verify(root / item["path"], item["sha256"])
            plan_path = root / "data/raw/fulltrace" / batch / ("clnode" + context["node"]) / "queue_plan.json"
            plan = json.loads(plan_path.read_text())
            if plan["model_size"] != "8b" or plan["mode"] != "fulltrace" or plan["node"] != context["node"]:
                raise ValueError("Unexpected collection plan")
            if plan["matching_tokenizer"] != "Llama 3.1":
                raise ValueError("Unexpected matching tokenizer")
            for code, record in plan["prompts"].items():
                prompt_path = plan_path.parent / "prompts" / (code + ".json")
                verify(prompt_path, record["sha256"])
                prompt_rows.append(dict(batch=batch, node=context["node"], condition=record["label"],
                                        path=str(prompt_path.relative_to(root)), original_source=record["source"],
                                        sha256=record["sha256"], n_prompts=record["n_prompts"],
                                        matching_tokenizer=plan["matching_tokenizer"],
                                        tokenizer_revision=plan.get("tokenizer_revision", "unspecified"),
                                        tokenizer_evidence=plan.get("tokenizer_evidence", "unspecified")))
        # Record the extractor used at collection time, without requiring current code to match it.
        for name, digest in manifest["extractor_sha256"].items():
            code = base / "extraction_code" / name if batch == BATCHES[1] else path / "extraction_code" / name
            verify(code, digest)
        frame = pd.read_csv(path / "all_whole.csv", dtype={"node": str})
        if set(frame.source_recording) != {item["source"] for item in input_records}:
            raise ValueError("Feature and raw-input manifests disagree")
        if batch == BATCHES[1]:
            original = pd.read_csv(root / final["source_feature_csv"], dtype={"node": str})
            common = [c for c in original if c in frame and c != "source_recording"]
            pd.testing.assert_frame_equal(
                frame.set_index("source_recording")[common].sort_index(),
                original.set_index("source_recording")[common].sort_index(),
            )
            validated = pd.read_csv(path / "validated_runs.csv")
            if not validated.status.eq("PASS").all() or set(validated.source_run) != set(frame.source_recording):
                raise ValueError("Features differ from finalized PASS set")
        for row in frame.itertuples(index=False):
            meta = json.loads((root / row.source_recording / "trace_meta.json").read_text())
            if not (meta["all_ok"] is True and meta["mode"] == "fulltrace" and meta["model_size"] == "8b"
                    and meta["n_prompts"] == 20 and meta["run_label"] == row.run_label
                    and meta["label"] == row.condition and meta["prompt_sha256"] == row.prompt_sha256
                    and meta["t_trace_start_ns"] == row.t_trace_start_ns
                    and meta["t_trace_end_ns"] == row.t_trace_end_ns):
                raise ValueError(f"Feature metadata mismatch: {row.run_label}")
        frames.append(frame)
    traces = pd.concat(frames, ignore_index=True)
    if traces.duplicated(["batch", "run_label"]).any():
        raise ValueError("Duplicate recording identities")
    prompts = pd.DataFrame(prompt_rows)
    if prompts.groupby("condition").sha256.nunique().gt(1).any():
        raise ValueError("Prompt sets differ across batches")
    for row in traces.itertuples(index=False):
        expected = prompts.loc[(prompts.batch == row.batch) & (prompts.node == row.node) & (prompts.condition == row.condition)]
        if len(expected) != 1 or row.prompt_sha256 != expected.sha256.iloc[0]:
            raise ValueError("Trace prompt differs from node snapshot")
    for column in ("n_prompts", "n_predict", "model_size", "llama_cpp_ref", "cpu_model"):
        if traces[column].nunique(dropna=False) != 1:
            raise ValueError(f"Mixed collection settings: {column}")
    if not traces["mode"].eq("whole_trace").all():
        raise ValueError("Unexpected feature unit")
    start = pd.to_datetime(traces.t_trace_start_ns, unit="ns", utc=True).dt.tz_convert(timezone)
    end = pd.to_datetime(traces.t_trace_end_ns, unit="ns", utc=True).dt.tz_convert(timezone)
    if start.isna().any() or end.isna().any() or (end <= start).any():
        raise ValueError("Invalid trace timestamps")
    traces["day"] = start.dt.strftime("%Y-%m-%d")
    traces["started_local"], traces["ended_local"] = start.astype(str), end.astype(str)
    traces["crosses_midnight"] = start.dt.date != end.dt.date
    excluded.extend(traces.loc[~traces.condition.isin(list(conditions)),
                               ["batch", "run_label", "condition"]].assign(reason="other condition (MP)").to_dict("records"))
    traces = traces.loc[traces.condition.isin(list(conditions))].copy()
    traces["core_power.throttle__per_cycle"] = traces["core_power.throttle__mean_rate"] / traces["cycles__mean_rate"]
    if not np.isfinite(traces[[s[0] for s in specs]]).all().all() or (traces[[s[0] for s in specs]] <= 0).any().any():
        raise ValueError("Features must be finite and positive")
    blocks, contrasts, unmatched = match_batches(traces, specs)
    keys = set(zip(blocks.batch, blocks.node))
    traces = traces.loc[[key in keys for key in zip(traces.batch, traces.node)]].reset_index(drop=True)
    return (traces, blocks, contrasts,
            pd.DataFrame([dict(path=p, sha256=s) for p, s in sources.items()]),
            pd.DataFrame(excluded), unmatched, prompts)


def match_batches(traces, specs):
    """All E×N pairs per node/batch, including runs on different dates."""
    blocks, contrasts, unmatched = [], [], []
    for (batch, node), cell in traces.groupby(["batch", "node"], sort=True):
        e = cell.loc[cell.condition == "emotional"].sort_values("round")
        n = cell.loc[cell.condition == "neutral"].sort_values("round")
        if e.empty or n.empty:
            unmatched.append(dict(batch=batch, node=node, emotional=len(e), neutral=len(n)))
            continue
        block = dict(batch=batch, node=node, block=f"{batch} / {node}", n_E=len(e), n_N=len(n),
                     runs_E=", ".join(e.run_label), runs_N=", ".join(n.run_label))
        blocks.append(block)
        for feature, label, scale, unit in specs:
            for i, er in enumerate(e.to_dict("records")):
                for j, nr in enumerate(n.to_dict("records")):
                    value = np.log(er[feature] / nr[feature]) if scale == "log_ratio" else er[feature] - nr[feature]
                    contrasts.append(dict(**block, feature=feature, label=label, scale=scale, unit=unit,
                                          E_run=er["run_label"], N_run=nr["run_label"], E_value=er[feature], N_value=nr[feature],
                                          contrast=value, effect=float(display_effect(value, scale)), model_point=(i == 0 or j == 0)))
    return (pd.DataFrame(blocks), pd.DataFrame(contrasts),
            pd.DataFrame(unmatched, columns=["batch", "node", "emotional", "neutral"]))


def block_summary_8b(contrasts):
    """Adapt the shared summary's required day column to collection batch."""
    return summarize_matched(contrasts.assign(day=contrasts.batch)).rename(columns={"day": "batch"})


def analyze_8b(contrasts, **kwargs):
    """Use node, batch, node/batch effects and omit whole batches or nodes.

    The shared engine requires a day column for residual bookkeeping only;
    its compatibility column holds batch labels, never calendar dates.
    """
    estimates, sensitivity, residuals, bootstrap = analyze_matched(
        contrasts.assign(day=contrasts.batch), effects=("block", "node", "batch"),
        omit=("batch", "node"), **kwargs)
    return estimates, sensitivity, residuals.rename(columns={"day": "batch"}), bootstrap


def superiority_groups_8b(traces, feature):
    """One superiority statistic per node and collection batch."""
    rows = []
    for (batch, node), cell in traces.groupby(["batch", "node"], sort=True):
        e = cell.loc[cell.condition == "emotional", feature].to_numpy(float)
        n = cell.loc[cell.condition == "neutral", feature].to_numpy(float)
        if not len(e) or not len(n):
            continue
        wins = float((e[:, None] > n).sum() + .5 * (e[:, None] == n).sum())
        rows.append(dict(batch=batch, node=node, block=f"{batch} / {node}", feature=feature,
                         m=len(e), k=len(n), pairs=len(e) * len(n), wins=wins,
                         theta=wins / (len(e) * len(n)), values=np.concatenate([e, n])))
    return pd.DataFrame(rows)


def rank_null(values, m):
    """Exact doubled-U probability mass via subset rank sums, including ties.

    Counts label assignments with dynamic programming rather than enumerating
    choose(m+k, m) assignments. Average ranks doubled are always integers.
    """
    ranks = np.rint(2 * rankdata(values, method="average")).astype(int)
    maximum = int(np.sort(ranks)[-m:].sum())
    counts = np.zeros((m + 1, maximum + 1))
    counts[0, 0] = 1
    for index, rank in enumerate(ranks):
        for chosen in range(min(m, index + 1), 0, -1):
            counts[chosen, rank:] += counts[chosen - 1, :-rank]
    support = np.flatnonzero(counts[m])
    mass = counts[m, support] / comb(len(values), m)
    return support - m * (m + 1), mass / mass.sum()


def rank_permutation(groups, repeats=200000, seed=42, max_grid=200000):
    """Stratified one-sided E>N tests; exact convolution or sampled exact nulls."""
    nulls = [rank_null(v, int(m)) for v, m in zip(groups["values"], groups.m)]
    pairs = groups.pairs.to_numpy(int)
    observed = theta_estimates(groups)
    scale = 2 * lcm(*map(int, pairs))
    rng = np.random.default_rng(seed)
    result = {}
    for name, weights, divisor, obs in (
        ("group", [scale // int(p) for p in pairs], len(groups) * scale, observed[0]),
        ("pair", [1] * len(groups), 2 * int(pairs.sum()), observed[1]),
    ):
        # Null support is doubled U, so group weights include the factor 1/2.
        if name == "group":
            divisor *= 2
        grid = sum(int(s[-1]) * w for (s, _), w in zip(nulls, weights)) + 1
        exact = grid <= max_grid
        if exact:
            distribution = np.array([1.0])
            for (support, mass), weight in zip(nulls, weights):
                distribution = np.convolve(distribution, np.bincount(support * weight, weights=mass))
            distribution /= distribution.sum()
            p = float(distribution[np.arange(len(distribution)) / divisor >= obs - 1e-12].sum())
        else:
            draws = np.column_stack([rng.choice(s, size=repeats, p=p) / (2 * count)
                                     for (s, p), count in zip(nulls, pairs)])
            statistic = draws.mean(axis=1) if name == "group" else draws @ pairs / pairs.sum()
            p = (1 + np.count_nonzero(statistic >= obs - 1e-12)) / (repeats + 1)
        result.update({f"p_{name}": p, f"exact_{name}": exact,
                       f"mc_se_{name}": 0.0 if exact else float(np.sqrt(p * (1 - p) / (repeats + 1)))})
    result["exact"] = result["exact_group"] and result["exact_pair"]
    return result


def theta_report_8b(traces, feature, subsets, repeats=20000, seed=42, permutation_repeats=200000):
    groups = superiority_groups_8b(traces, feature)
    rows = []
    for name, keep in subsets.items():
        sub = groups.loc[keep(groups)].reset_index(drop=True)
        if sub.empty:
            continue
        group, pair = theta_estimates(sub)
        boot = theta_bootstrap(sub, "block", repeats, seed)
        test = rank_permutation(sub, permutation_repeats, seed)
        rows.append(dict(subset=name, feature=feature, n_groups=len(sub), n_pairs=int(sub.pairs.sum()),
                         n_nodes=sub.node.nunique(), n_batches=sub.batch.nunique(), theta_group=group,
                         theta_pair=pair, **{k: v for k, v in boot.items() if k not in ("cluster", "n_clusters")},
                         **test, groups_all_first=int((sub.theta == 1).sum()), groups_all_second=int((sub.theta == 0).sum())))
    return groups.drop(columns="values"), pd.DataFrame(rows)
