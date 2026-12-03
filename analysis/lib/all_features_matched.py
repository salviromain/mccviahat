"""Exploratory, multiplicity-controlled scan of eligible matched features.

The randomized unit is the whole condition set (one fulltrace or 20 isolated
measurements). Match rounds inside node/batch; never permute individual prompts.
Existing two-feature notebooks and historical loaders are not modified.
"""
from pathlib import Path
from math import comb
import json

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from fulltrace_8b import prepare_8b
from isolated_batch014 import load_batch014, sha

RATIO = "core_power.throttle__per_cycle"
SCOPES = (
    ("fulltrace_8b", "E_vs_N", "emotional", "neutral"),
    ("fulltrace_70b", "E_vs_N", "emotional", "neutral"),
    ("fulltrace_70b", "E_vs_MP", "emotional", "mechanicalprime"),
    ("fulltrace_70b", "MP_vs_N", "mechanicalprime", "neutral"),
    ("isolated_8b", "E_vs_N", "emotional", "neutral"),
    ("isolated_70b", "E_vs_N", "emotional", "neutral"),
)
DEPENDENCIES = ("all_features_matched.py", "fulltrace_8b.py", "isolated_batch014.py")
LOG_METRICS = {"mean_rate", "variance", "p90_p10", "per_cycle"}
EXCLUDED_METRICS = {"slope", "burst_clustering"}


def outcome_features(features):
    """Exclude retired metrics, including those retained in frozen input CSVs."""
    return [c for c in features if "__" in c and c.rsplit("__", 1)[-1] not in EXCLUDED_METRICS]


def _load_70b_fulltrace(root):
    base = root / "data/features/fulltrace/batch_012_70b"
    provenance = root / "data/provenance/batch_012_70b"
    path = provenance / "manifest.json"
    manifest = json.loads(path.read_text())
    sources = [dict(path=str(path.relative_to(root)), sha256=sha(path))]
    for record in manifest["files"] + manifest["prompt_matching"]["prompt_files"]:
        if sha(root / record["path"]) != record["sha256"]:
            raise ValueError(f"Batch 012 input changed: {record['path']}")
        sources.append(dict(path=record["path"], sha256=record["sha256"]))
    frame = pd.read_csv(base / "batch_012_70b_all_whole.csv")
    expected = {f"{node}_{r}{code}" for node in (224, 233, 246, 248)
                for r in range(1, 9) for code in ("e", "n", "mp")}
    if len(frame) != 96 or not frame.run_label.is_unique or set(frame.run_label) != expected:
        raise ValueError("Unexpected batch 012 recording identities")
    if not frame.n_prompts.eq(20).all() or not frame["mode"].eq("whole_trace").all():
        raise ValueError("Unexpected batch 012 recording unit")
    individual = sorted((base / "individual").glob("*_whole.csv"))
    if len(individual) != 96:
        raise ValueError("Expected 96 individual feature files")
    for p in individual:
        one = pd.read_csv(p)
        pd.testing.assert_frame_equal(one, frame.loc[frame.run_label == one.run_label.iloc[0]].reset_index(drop=True))
    plans = pd.concat([pd.read_csv(p, comment="#") for p in
                       sorted((provenance / "queue_plans").glob("queue_plan_*.csv"))], ignore_index=True)
    if len(plans) != 96 or not plans.run_label.is_unique or set(plans.run_label) != expected:
        raise ValueError("Unexpected batch 012 queue plan")
    frame = frame.merge(plans[["run_label", "round", "order_in_round", "position", "label"]],
                        on="run_label", validate="one_to_one")
    if not frame.condition.eq(frame.label).all():
        raise ValueError("Batch 012 feature/plan condition mismatch")
    frame["node"] = frame.run_label.str.extract(r"^(\d+)_", expand=False)
    frame["batch"] = "batch_012_70b"
    frame["model_size"] = "70b"
    info = dict(n_available=96, matching=manifest["prompt_matching"],
                raw_metadata_available=False, source="feature-only collaborator delivery")
    return frame, pd.DataFrame(sources).drop_duplicates("path"), info


def load_datasets(root):
    root = Path(root).resolve()
    datasets, source_tables, metadata = {}, [], {}
    frame, _, _, sources, excluded, _, prompts = prepare_8b(
        root, features=[RATIO, "core_power.throttle__mean_rate"])
    datasets["fulltrace_8b"] = frame
    source_tables.append(sources.assign(dataset="fulltrace_8b"))
    metadata["fulltrace_8b"] = dict(n_available=len(frame) + int(excluded.reason.eq("other condition (MP)").sum()), n_selected=len(frame),
        batches=sorted(frame.batch.unique()), raw_metadata_available=True,
        prompt_provenance=prompts.to_dict("records"), excluded=excluded.fillna("").to_dict("records"))
    frame, sources, info = _load_70b_fulltrace(root)
    datasets["fulltrace_70b"] = frame
    source_tables.append(sources.assign(dataset="fulltrace_70b"))
    metadata["fulltrace_70b"] = info
    for model in ("8b", "70b"):
        dataset = f"isolated_{model}"
        frame, _, prompts, sources, excluded, tokenizer = load_batch014(root, model)
        path = root / "data/features/isolated" / f"batch_014_{model}_isolated/final_complete/all_prompts.csv"
        expected = sources.set_index("path").loc[str(path.relative_to(root)), "sha256"]
        if sha(path) != expected:
            raise ValueError("Final prompt-feature snapshot changed")
        extra = pd.read_csv(path)
        columns = [c for c in extra if "__" in c and c not in frame]
        frame = frame.merge(extra[["source_recording", *columns]], on="source_recording", validate="one_to_one")
        datasets[dataset] = frame
        source_tables.append(sources.assign(dataset=dataset))
        metadata[dataset] = dict(n_available=len(frame), batches=sorted(frame.batch.unique()),
            prompt_provenance=prompts.to_dict("records"), counting_tokenizer=tokenizer,
            raw_metadata_available=True, excluded=excluded.fillna("").to_dict("records"))
    for name, frame in datasets.items():
        frame = frame.copy()
        frame["node"] = frame.node.astype(str)
        frame["set_id"] = frame.batch + "/" + frame.node + "/" + frame.run_label
        frame["round_id"] = frame.batch + "/" + frame.node + "/" + frame["round"].astype(str)
        frame["stratum"] = frame.batch + "/" + frame.node
        frame[RATIO] = frame["core_power.throttle__mean_rate"] / frame["cycles__mean_rate"]
        frame["dataset"] = name
        datasets[name] = frame
    return datasets, pd.concat(source_tables, ignore_index=True), metadata


def feature_catalog(frame, features):
    """Classify eligible planned features without dropping measurements or imputing."""
    rows = []
    for feature in outcome_features(features):
        values = frame[feature].to_numpy(float)
        finite = np.isfinite(values)
        if not finite.all():
            status, reason = "unavailable", "undefined or nonfinite values in matched measurements; no imputation"
        else:
            span = np.ptp(values)
            tolerance = 64 * np.finfo(float).eps * max(1., float(np.max(np.abs(values))))
            if span <= tolerance:
                status, reason = "constant", "constant or variation at floating-point precision; uninformative"
            else:
                status, reason = "testable", "complete and variable"
        positive = bool(finite.all() and np.all(values > 0))
        metric = feature.rsplit("__", 1)[-1]
        scale = "log" if positive and metric in LOG_METRICS else "original"
        rows.append(dict(feature=feature, indicator=feature.rsplit("__", 1)[0], metric=metric,
                         status=status, reason=reason, scale=scale, n_measurements=len(values),
                         n_nonfinite=int((~finite).sum()), n_zero=int((values == 0).sum()),
                         n_negative=int((values < 0).sum()),
                         minimum=float(np.min(values)) if finite.all() else np.nan,
                         maximum=float(np.max(values)) if finite.all() else np.nan,
                         unit="% geometric-mean difference" if scale == "log" else "original feature units"))
    return pd.DataFrame(rows)


def prepare_scope(frame, first="emotional", second="neutral", isolated=False):
    """Keep complete first/second packets in the same node/batch/randomized round."""
    frame = frame.loc[frame.condition.isin([first, second])].copy().reset_index(drop=True)
    features = sorted(outcome_features(frame))
    pair_indices, meta, unmatched = [], [], []
    required = 20 if isolated else 1
    for (batch, node, rnd), cell in frame.groupby(["batch", "node", "round"], sort=True):
        a, b = cell.loc[cell.condition == first], cell.loc[cell.condition == second]
        if a.empty or b.empty:
            unmatched.extend(cell[["batch", "node", "round", "condition", "set_id"]].drop_duplicates().to_dict("records"))
            continue
        for packet in (a, b):
            if len(packet) != required or packet.set_id.nunique() != 1:
                raise ValueError("Ambiguous or incomplete condition packet")
            if isolated and set(packet.prompt_index) != set(range(20)):
                raise ValueError("Incomplete prompt schedule")
        pair_indices.append((a.index.to_numpy(), b.index.to_numpy()))
        meta.append(dict(batch=batch, node=node, round=rnd, stratum=f"{batch}/{node}",
                         round_id=a.round_id.iloc[0], first_set=a.set_id.iloc[0], second_set=b.set_id.iloc[0]))
    if not pair_indices:
        raise ValueError("No matched rounds")
    selected_indices = np.concatenate([np.concatenate([a, b]) for a, b in pair_indices])
    matched = frame.loc[selected_indices].copy()
    catalog = feature_catalog(matched, features)
    raw = frame[features].to_numpy(float)
    safe = np.where(np.isfinite(raw), raw, 0.)  # Unavailable columns never receive inference.
    transformed = safe.copy()
    for j, row in enumerate(catalog.itertuples(index=False)):
        if row.scale == "log":
            transformed[:, j] = np.log(np.where(safe[:, j] > 0, safe[:, j], 1.))
    gaps, theta = [], []
    for ai, bi in pair_indices:
        a, b = safe[ai], safe[bi]
        gaps.append(transformed[ai].mean(axis=0) - transformed[bi].mean(axis=0))
        wins = (a[:, None, :] > b[None, :, :]).sum(axis=(0, 1))
        ties = (a[:, None, :] == b[None, :, :]).sum(axis=(0, 1))
        theta.append((wins + .5 * ties) / (len(ai) * len(bi)))
    rounds = pd.DataFrame(meta)
    counts = rounds.groupby("stratum").round_id.transform("size").to_numpy(float)
    weights = 1 / (rounds.stratum.nunique() * counts)
    return dict(features=features, catalog=catalog, gaps=np.array(gaps), theta=np.array(theta),
                rounds=rounds, weights=weights, matched=matched, transformed=transformed,
                unmatched=pd.DataFrame(unmatched, columns=["batch", "node", "round", "condition", "set_id"]),
                n_input=len(frame), first=first, second=second,
                n_matched_measurements=len(matched))


def joint_packet_tests(terms, repeats=199999, seed=42, exact_limit=22):
    """Two-sided joint sign-flip tests, one matrix column per planned statistic.

    Common allocations preserve feature dependencies. Small effective numbers
    of nonzero round contributions are enumerated exactly, including ties.
    """
    terms = np.asarray(terms, float)
    if terms.ndim != 2 or not np.isfinite(terms).all():
        raise ValueError("A finite round-by-statistic matrix is required")
    maxima = np.max(np.abs(terms), axis=0)
    normalized = np.divide(terms, maxima, out=np.zeros_like(terms), where=maxima > 0)
    norms = np.sqrt((normalized ** 2).sum(axis=0))
    normalized = np.divide(normalized, norms, out=np.zeros_like(normalized), where=norms > 0)
    observed = np.abs(normalized.sum(axis=0))
    rows = [None] * terms.shape[1]
    sampled = []
    for j in range(terms.shape[1]):
        active = normalized[:, j][normalized[:, j] != 0]
        if len(active) and np.all(np.abs(active) == abs(active[0])):
            # Equal-magnitude terms have an exact binomial null regardless of
            # round count (e.g. fulltrace superiority with equal round weights).
            n = len(active)
            support = (2 * np.arange(n+1) - n) * abs(active[0])
            hit = sum(comb(n, k) for k in range(n+1) if abs(support[k]) >= observed[j] - 1e-12)
            total = 2 ** n
            p = hit / total
            rows[j] = dict(p=p, exact=True, assignments=total, exceedances=hit,
                           p_mc_low=p, p_mc_high=p, mc_se=0., active_rounds=n)
            continue
        if len(active) > exact_limit:
            sampled.append(j)
            continue
        distribution = np.array([0.])
        for value in active:
            distribution = np.concatenate([distribution + value, distribution - value])
        hits = int((np.abs(distribution) >= observed[j] - 1e-12).sum())
        p = hits / len(distribution)
        rows[j] = dict(p=p, exact=True, assignments=len(distribution), exceedances=hits,
                       p_mc_low=p, p_mc_high=p, mc_se=0., active_rounds=len(active))
    if sampled:
        rng = np.random.default_rng(seed)
        selected = normalized[:, sampled]
        hits = np.zeros(len(sampled), dtype=np.int64)
        for start in range(0, repeats, 2048):
            count = min(2048, repeats - start)
            signs = 2 * rng.integers(0, 2, size=(count, len(terms)), dtype=np.int8) - 1
            draws = signs @ selected
            hits += (np.abs(draws) >= observed[sampled] - 1e-12).sum(axis=0)
        for j, hit in zip(sampled, hits):
            p = (int(hit) + 1) / (repeats + 1)
            low = 0. if hit == 0 else float(stats.beta.ppf(.025, hit, repeats - hit + 1))
            high = 1. if hit == repeats else float(stats.beta.ppf(.975, hit + 1, repeats - hit))
            rows[j] = dict(p=p, exact=False, assignments=repeats, exceedances=int(hit),
                           p_mc_low=low, p_mc_high=high, mc_se=float(np.sqrt(p * (1-p) / (repeats+1))),
                           active_rounds=int(np.count_nonzero(normalized[:, j])))
    return pd.DataFrame(rows)


def conditional_intervals(scope, repeats=19999, seed=42):
    """Resample whole paired rounds within fixed node/batch strata."""
    values = np.column_stack([scope["gaps"], scope["theta"]])
    rng = np.random.default_rng(seed)
    draws = np.zeros((repeats, values.shape[1]))
    strata = scope["rounds"].stratum
    for label in sorted(strata.unique()):
        keep = (strata == label).to_numpy()
        n = int(keep.sum())
        counts = rng.multinomial(n, np.full(n, 1/n), size=repeats)
        draws += (counts @ values[keep]) / (n * strata.nunique())
    return np.quantile(draws, [.025, .975], axis=0)


def adjust_family(tests):
    tests = tests.copy()
    tests["p_holm_global"] = multipletests(tests.p, method="holm")[1]
    tests["q_bh_global"] = multipletests(tests.p, method="fdr_bh")[1]
    tests["q_by_global"] = multipletests(tests.p, method="fdr_by")[1]
    tests["holm_significant"] = tests.p_holm_global < .05
    tests["fdr_significant"] = tests.q_bh_global < .05
    for bound in ("low", "high"):
        tests[f"p_holm_mc_{bound}"] = multipletests(tests[f"p_mc_{bound}"], method="holm")[1]
    tests["mc_decision_uncertain"] = (tests.p_holm_mc_low < .05) & (tests.p_holm_mc_high >= .05)
    tests["global_family_size"] = len(tests)
    for _, idx in tests.groupby(["dataset", "comparison"]).groups.items():
        tests.loc[idx, "p_holm_within_comparison"] = multipletests(tests.loc[idx, "p"], method="holm")[1]
    return tests


def length_sensitivity(scope):
    """Descriptive 40-text length adjustment; no post-selection p-values."""
    frame = scope["matched"]
    if "prompt_id" not in frame or "n_tokens" not in frame:
        return pd.DataFrame()
    rows = []
    for row in scope["catalog"].itertuples(index=False):
        if row.status != "testable":
            continue
        values = np.log(frame[row.feature]) if row.scale == "log" else frame[row.feature]
        data = frame.assign(value=values).groupby(
            ["stratum", "condition", "prompt_id", "prompt_index", "n_tokens"]).value.mean().reset_index()
        items = data.groupby(["condition", "prompt_id", "prompt_index", "n_tokens"]).value.mean().reset_index()
        e = items.condition.eq(scope["first"]).to_numpy(float)
        length = (items.n_tokens - items.n_tokens.mean()).to_numpy(float) / 100
        position = (items.prompt_index - 9.5).to_numpy(float)
        for name, predictors in [("unadjusted", [e]), ("input length", [e, length]),
                                 ("input length + position", [e, length, position])]:
            design = np.column_stack([np.ones(len(items)), *predictors])
            if np.linalg.matrix_rank(design) < design.shape[1]:
                estimate = np.nan
            else:
                estimate = float(np.linalg.lstsq(design, items.value.to_numpy(), rcond=None)[0][1])
            rows.append(dict(feature=row.feature, specification=name, scale=row.scale, estimate=estimate,
                             display_estimate=100*np.expm1(estimate) if row.scale == "log" else estimate,
                             n_distinct_texts=len(items), note="descriptive text-level coefficient; no inferential p-value"))
    return pd.DataFrame(rows)


def run_all(root, permutations=199999, bootstraps=19999, seed=42):
    root = Path(root).resolve()
    out = root / "results/all_features_matched"
    out.mkdir(parents=True, exist_ok=True)
    datasets, sources, metadata = load_datasets(root)
    scopes, reports, tests = {}, [], []
    for i, (dataset, comparison, first, second) in enumerate(SCOPES):
        print(f"Preparing {dataset}: {comparison}", flush=True)
        scope = prepare_scope(datasets[dataset], first, second, dataset.startswith("isolated"))
        scopes[(dataset, comparison)] = scope
        count = len(scope["features"])
        valid = scope["catalog"].status.eq("testable").to_numpy()
        terms = scope["weights"][:, None] * np.column_stack([scope["gaps"], scope["theta"] - .5])
        terms[:, ~np.tile(valid, 2)] = 0.
        test = joint_packet_tests(terms, permutations, seed + i)
        test["feature"] = scope["features"] * 2
        test["statistic"] = ["mean_difference"] * count + ["theta"] * count
        test["dataset"], test["comparison"] = dataset, comparison
        test["status"] = list(scope["catalog"].status) * 2
        tests.append(test)
        low, high = conditional_intervals(scope, bootstraps, seed + i)
        point = scope["weights"] @ scope["gaps"]
        theta = scope["weights"] @ scope["theta"]
        report = scope["catalog"].copy()
        report["dataset"], report["comparison"] = dataset, comparison
        report["first"], report["second"] = first, second
        report["n_input_recordings"] = scope["n_input"]
        report["n_matched_recordings"] = scope["n_matched_measurements"]
        report["n_rounds"] = len(scope["rounds"])
        report["n_strata"] = scope["rounds"].stratum.nunique()
        report["n_nodes"] = scope["rounds"].node.nunique()
        report["estimate"], report["ci_low"], report["ci_high"] = point, low[:count], high[:count]
        report["theta"], report["theta_low"], report["theta_high"] = theta, low[count:], high[count:]
        for column in ("estimate", "ci_low", "ci_high"):
            displayed = report[column].copy()
            logged = report.scale.eq("log")
            displayed.loc[logged] = 100 * np.expm1(report.loc[logged, column])
            report["display_"+column] = displayed
        uninformative = report.status.ne("testable")
        report.loc[uninformative, ["estimate", "ci_low", "ci_high", "theta", "theta_low", "theta_high",
                                 "display_estimate", "display_ci_low", "display_ci_high"]] = np.nan
        reports.append(report)
        print(f"Finished {dataset}/{comparison}: {count} planned features, {valid.sum()} testable, {len(scope['rounds'])} rounds", flush=True)
    tests = adjust_family(pd.concat(tests, ignore_index=True))
    report = pd.concat(reports, ignore_index=True)
    for statistic, prefix in [("mean_difference", "mean"), ("theta", "theta")]:
        table = tests.loc[tests.statistic == statistic].copy()
        keys = ["dataset", "comparison", "feature"]
        columns = ["p", "exact", "assignments", "p_mc_low", "p_mc_high", "p_holm_global", "q_bh_global", "q_by_global",
                   "holm_significant", "fdr_significant", "mc_decision_uncertain", "p_holm_within_comparison"]
        report = report.merge(table[[*keys, *columns]].rename(columns={c: prefix+"_"+c for c in columns}),
                              on=keys, validate="one_to_one")
    report["any_holm_significant"] = report.mean_holm_significant | report.theta_holm_significant
    report["any_fdr_significant"] = report.mean_fdr_significant | report.theta_fdr_significant
    report["best_p_holm"] = report[["mean_p_holm_global", "theta_p_holm_global"]].min(axis=1)
    paths = []

    def save(frame, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        paths.append(path)

    save(report, out / "all_feature_results.csv")
    save(tests, out / "all_tests.csv")
    save(sources, out / "input_checksums.csv")
    summary = []
    for dataset, comparison, first, second in SCOPES:
        scope = scopes[(dataset, comparison)]
        selected = report.loc[(report.dataset == dataset) & (report.comparison == comparison)]
        folder = out / dataset / comparison
        save(selected, folder / "feature_results.csv")
        save(scope["rounds"], folder / "matched_rounds.csv")
        save(scope["unmatched"], folder / "unmatched_packets.csv")
        round_rows = []
        for j, feature in enumerate(scope["features"]):
            if scope["catalog"].status.iloc[j] == "testable":
                round_rows.append(scope["rounds"].assign(feature=feature, contrast=scope["gaps"][:, j], theta=scope["theta"][:, j]))
        save(pd.concat(round_rows, ignore_index=True) if round_rows else pd.DataFrame(), folder / "round_statistics.csv")
        length = length_sensitivity(scope)
        if len(length):
            save(length, folder / "length_sensitivity.csv")
        omission_rows = []
        flagged = selected.loc[selected.any_holm_significant | selected.any_fdr_significant, "feature"]
        for grouping in ("node", "batch"):
            if scope["rounds"][grouping].nunique() < 2:
                continue
            for value in sorted(scope["rounds"][grouping].unique()):
                keep = (scope["rounds"][grouping] != value).to_numpy()
                remaining = scope["rounds"].loc[keep]
                counts = remaining.groupby("stratum").round_id.transform("size").to_numpy(float)
                weights = 1 / (remaining.stratum.nunique() * counts)
                for feature in flagged:
                    j = scope["features"].index(feature)
                    estimate = weights @ scope["gaps"][keep, j]
                    scale = scope["catalog"].scale.iloc[j]
                    omission_rows.append(dict(feature=feature, omitted_type=grouping, omitted=str(value),
                        n_rounds=len(remaining), theta=weights @ scope["theta"][keep, j], estimate=estimate,
                        display_estimate=100*np.expm1(estimate) if scale == "log" else estimate))
        save(pd.DataFrame(omission_rows, columns=["feature", "omitted_type", "omitted", "n_rounds", "theta", "estimate", "display_estimate"]), folder / "omission_sensitivity.csv")
        summary.append(dict(dataset=dataset, comparison=comparison, n_planned_features=len(selected),
            n_testable=int(selected.status.eq("testable").sum()), n_constant=int(selected.status.eq("constant").sum()),
            n_unavailable=int(selected.status.eq("unavailable").sum()), n_rounds=len(scope["rounds"]),
            n_input_recordings=scope["n_input"], n_matched_recordings=scope["n_matched_measurements"],
            n_nodes=scope["rounds"].node.nunique(), n_strata=scope["rounds"].stratum.nunique(),
            n_holm_features=int(selected.any_holm_significant.sum()), n_fdr_features=int(selected.any_fdr_significant.sum())))
    save(pd.DataFrame(summary), out / "summary.csv")
    dependencies = {name: sha(root / "analysis/lib" / name) for name in DEPENDENCIES}
    for source in sources.drop_duplicates("path").itertuples(index=False):
        if sha(root / source.path) != source.sha256:
            raise ValueError(f"Input changed while scanning: {source.path}")
    manifest = dict(permutations=permutations, bootstraps=bootstraps, seed=seed,
        excluded_metrics=sorted(EXCLUDED_METRICS),
        exclusion_reason="Slope mixes activity and sampling duration; burst_clustering is permutation-invariant tail count share, not temporal clustering. Both retired after measurement audits, before this revised exploratory scan. Frozen inputs retain original columns.",
        global_hypotheses=len(tests), unique_feature_comparisons=len(report),
        scopes=[list(s) for s in SCOPES], metadata=metadata, dependency_sha256=dependencies,
        hypothesis="two-sided mean-scale and superiority differences; whole-packet randomization within rounds",
        family="Holm FWER and secondary BH FDR across all planned feature/statistic/comparison tests; unavailable and constant tests retained with p=1",
        interval="paired-round bootstrap within fixed node/batch strata; pointwise, fixed prompt bundles",
        source_assumptions=["recorded randomized condition-set order", "no carryover/interference", "noninformative completion/stopping"],
        outputs=[dict(path=str(p.relative_to(root)), sha256=sha(p)) for p in paths])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return out


def ensure_results(root, rebuild=False, permutations=199999, bootstraps=19999, seed=42):
    root = Path(root).resolve()
    out = root / "results/all_features_matched"
    path = out / "manifest.json"
    if rebuild or not path.exists():
        return run_all(root, permutations, bootstraps, seed)
    manifest = json.loads(path.read_text())
    for key, expected in [("permutations", permutations), ("bootstraps", bootstraps), ("seed", seed)]:
        if manifest[key] != expected:
            raise ValueError("Scan settings differ from saved results; set REBUILD=True to recompute the whole family")
    for name, expected in manifest["dependency_sha256"].items():
        if sha(root / "analysis/lib" / name) != expected:
            raise ValueError("Analysis code changed; set REBUILD=True to recompute the whole family")
    for item in manifest["outputs"]:
        if sha(root / item["path"]) != item["sha256"]:
            raise ValueError(f"Saved scan output changed: {item['path']}")
    sources = pd.read_csv(out / "input_checksums.csv").drop_duplicates("path")
    for row in sources.itertuples(index=False):
        if sha(root / row.path) != row.sha256:
            raise ValueError(f"Input changed since scan: {row.path}")
    return out
