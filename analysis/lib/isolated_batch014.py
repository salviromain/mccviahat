"""Batch 014 isolated analysis: whole-set randomization and repeated prompts.

One model size per analysis. Calendar days are audit metadata, never groups.
Historical loaders, raw files, and finalized feature snapshots are read-only.
"""
from pathlib import Path
import hashlib
import json
import random
import shutil
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import hstack

FEATURES = ("core_power.throttle__per_cycle", "core_power.throttle__mean_rate")
LABELS = dict(zip(FEATURES, ("PTE / cycles", "PTE mean rate")))
TOKENIZER_REPO = "unsloth/Meta-Llama-3.1-70B-Instruct"
TOKENIZER_REVISION = "1fdd0a465a29664d155aee8a9f77c55a65cc8d5f"
TOKENIZER_SHA256 = "79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def counting_tokenizer(root):
    """Preserve the pinned, cached tokenizer with the local-only data bundle."""
    from tokenizers import Tokenizer
    out = Path(root) / "data/provenance/isolated_batch014_analysis" / TOKENIZER_REVISION
    path = out / "tokenizer.json"
    if not path.exists():
        cache = Path.home() / ".cache/huggingface/hub" / ("models--" + TOKENIZER_REPO.replace("/", "--"))
        original = cache / "snapshots" / TOKENIZER_REVISION / "tokenizer.json"
        if not original.exists():
            raise FileNotFoundError(f"Supply the pinned tokenizer at {path}; no network download is attempted")
        if sha(original) != TOKENIZER_SHA256:
            raise ValueError("Cached counting tokenizer hash mismatch")
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, path)
    if sha(path) != TOKENIZER_SHA256:
        raise ValueError("Counting tokenizer changed")
    return Tokenizer.from_file(str(path)), path


def validate_sets(trials, n_prompts=20):
    """Reject missing, duplicated or misidentified prompt measurements."""
    if trials.duplicated(["set_id", "prompt_index"]).any():
        raise ValueError("Duplicate trial identity")
    for _, cell in trials.groupby("set_id"):
        if len(cell) != n_prompts or set(cell.prompt_index) != set(range(n_prompts)):
            raise ValueError("Each condition set must contain all 20 prompt positions exactly once")
        for column in ("condition", "node", "batch", "round", "order_in_round"):
            if cell[column].nunique(dropna=False) != 1:
                raise ValueError(f"Mixed {column} within condition set")
    if trials.groupby(["node", "round", "condition"]).set_id.nunique().gt(1).any():
        raise ValueError("Duplicate condition set in a node/round")


def load_batch014(root, model_size, extra=()):
    """Load only finalized PASS sets, verifying prompts, queues and raw inputs.

    `extra` names further feature columns to keep (for example
    "instructions__mean_rate"); by default only the outcomes and cycles are kept."""
    root = Path(root).resolve()
    if model_size not in ("8b", "70b"):
        raise ValueError("Choose 8b or 70b")
    batch = f"batch_014_{model_size}_isolated"
    base = root / "data/features/isolated" / batch
    final_dir = base / "final_complete"
    sources = {}

    def verify(path, expected=None):
        path = Path(path)
        digest = sha(path)
        if expected is not None and digest != expected:
            raise ValueError(f"Input hash mismatch: {path}")
        relative = str(path.relative_to(root))
        if relative in sources and sources[relative] != digest:
            raise ValueError(f"Input changed during loading: {path}")
        sources[relative] = digest

    final_path = final_dir / "finalization_manifest.json"
    extraction_path = base / "extraction_manifest.json"
    final = json.loads(final_path.read_text())
    extraction = json.loads(extraction_path.read_text())
    verify(final_path)
    verify(extraction_path, final["source_extraction_manifest_sha256"])
    verify(root / final["source_feature_csv"], final["source_feature_sha256"])
    for name in ("all_prompts.csv", "validated_runs.csv", "input_manifest.jsonl", "excluded_runs.csv"):
        verify(final_dir / name)
    for record in final["run_evidence"]:
        verify(root / record["path"], record["sha256"])
    input_records = [json.loads(line) for line in (final_dir / "input_manifest.jsonl").read_text().splitlines()]
    for record in input_records:
        if record["status"] != "ok":
            raise ValueError("Unsuccessful cached extraction")
        for name, evidence in record["inputs"].items():
            verify(root / name, evidence["sha256"])
    for name, digest in extraction["extractor_sha256"].items():
        verify(base / "extraction_code" / name, digest)
    frame = pd.read_csv(final_dir / "all_prompts.csv", dtype={"node": str})
    original = pd.read_csv(root / final["source_feature_csv"], dtype={"node": str})
    common = [c for c in original if c in frame and c != "source_recording"]
    original = original.loc[original.source_recording.isin(frame.source_recording)]
    pd.testing.assert_frame_equal(frame.set_index("source_recording")[common].sort_index(),
                                  original.set_index("source_recording")[common].sort_index())
    frame = frame.loc[:, [c for c in frame if "__" not in c or c in FEATURES or c == "cycles__mean_rate"
                          or c in extra]].copy()
    if len(frame) != final["final_rows"] or set(frame.source_recording) != {r["source"] for r in input_records}:
        raise ValueError("Finalized feature and input manifests disagree")
    if not (frame.batch.eq(batch).all() and frame.model_size.eq(model_size).all() and frame["mode"].eq("per_prompt").all()):
        raise ValueError("Unexpected batch/model/recording mode")
    if frame.n_predict.nunique(dropna=False) != 1:
        raise ValueError("Mixed generation limits")

    tokenizer, tokenizer_path = counting_tokenizer(root)
    verify(tokenizer_path, TOKENIZER_SHA256)
    prompts, plans = [], {}
    for context in extraction["source_contexts"]:
        for evidence in context["context_inputs"]:
            verify(root / evidence["path"], evidence["sha256"])
        node = context["node"]
        plan_path = root / "data/raw/isolated" / batch / ("clnode" + node) / "queue_plan.json"
        plan = json.loads(plan_path.read_text())
        if plan["node"] != node or plan["mode"] != "isolated" or plan["model_size"] != model_size:
            raise ValueError("Collection plan identity mismatch")
        if plan["matching_tokenizer"] != "Llama 3.1":
            raise ValueError("Unexpected prompt-matching tokenizer")
        plans[node] = plan
        for code, record in plan["prompts"].items():
            path = plan_path.parent / "prompts" / (code + ".json")
            verify(path, record["sha256"])
            items = json.loads(path.read_text())
            if len(items) != 20 or record["n_prompts"] != 20:
                raise ValueError("Expected 20 frozen prompts per condition")
            for index, item in enumerate(items):
                text = item["instructions"]
                text_sha = hashlib.sha256(text.encode()).hexdigest()
                tokens = tokenizer.encode(text, add_special_tokens=True).ids
                if not tokens or tokens[0] != 128000:
                    raise ValueError("Counting convention must include exactly the Llama BOS prefix")
                prompts.append(dict(node=node, batch=batch, condition=record["label"], prompt_index=index,
                                    prompt_id=record["label"] + ":" + text_sha,
                                    text_sha256=text_sha, title=item.get("title", ""), n_tokens=len(tokens),
                                    prompt_file=str(path.relative_to(root)), prompt_sha256=record["sha256"],
                                    matching_tokenizer=plan["matching_tokenizer"],
                                    matching_evidence=plan["tokenizer_evidence"],
                                    matching_revision=plan.get("tokenizer_revision", "unspecified")))
    provenance = pd.DataFrame(prompts)
    if provenance.groupby(["condition", "prompt_index"]).text_sha256.nunique().gt(1).any():
        raise ValueError("Prompt texts differ across nodes")
    prompt_table = provenance.drop_duplicates(["condition", "prompt_index"])[
        ["condition", "prompt_index", "prompt_id", "text_sha256", "title", "n_tokens"]].reset_index(drop=True)
    frame = frame.merge(prompt_table, on=["condition", "prompt_index"], validate="many_to_one")
    frame["set_id"] = frame.batch + "/" + frame.node + "/" + frame.run_label
    frame["round_id"] = frame.batch + "/" + frame.node + "/" + frame["round"].astype(str)
    validated = pd.read_csv(final_dir / "validated_runs.csv", dtype={"node": str})
    if not validated.status.eq("PASS").all() or set(validated.run_label) != set(frame.run_label):
        raise ValueError("Finalized feature rows disagree with validated condition sets")
    queue_rows = []
    for row in frame[["node", "run_label", "round", "condition", "set_id"]].drop_duplicates().itertuples(index=False):
        run = root / "data/raw/isolated" / batch / ("clnode" + row.node) / row.run_label
        meta = json.loads((run / "isolated_run_meta.json").read_text())
        queue_path = run / "queue_provenance.json"
        verify(queue_path)
        queue = json.loads(queue_path.read_text())
        plan = plans[row.node]
        if plan["continuous"]:
            order = list(plan["conditions"])
            random.Random(f'{plan["seed"]}:{row.round}').shuffle(order)
            code = order[queue["order_in_round"] - 1]
        else:
            code = next(r["condition"] for r in plan["rows"] if r["run_label"] == row.run_label)
        expected_hash = plan["prompts"][code]["sha256"]
        plan_path = run.parent / "queue_plan.json"
        if not (queue["plan_sha256"] == sha(plan_path) and queue["node"] == row.node
                and queue["condition"] == code and queue["label"] == row.condition
                and queue["run_label"] == row.run_label and queue["round"] == row.round
                and meta["model_size"] == model_size and meta["label"] == row.condition
                and meta["n_prompts"] == 20 and meta["prompt_sha256"] == expected_hash):
            raise ValueError(f"Condition set/queue mismatch: {row.run_label}")
        verify(run / "prompt_set.json", expected_hash)
        queue_rows.append(dict(set_id=row.set_id, order_in_round=queue["order_in_round"],
                               position=queue["position"], expected_prompt_sha=expected_hash))
    frame = frame.merge(pd.DataFrame(queue_rows), on="set_id", validate="many_to_one")
    for row in frame.itertuples(index=False):
        path = root / row.source_recording / "trial_meta.json"
        if not path.resolve().is_relative_to((root / "data/raw/isolated" / batch).resolve()):
            raise ValueError("Source escaped selected batch")
        meta = json.loads(path.read_text())
        if not (meta["ok"] is True and meta["model_size"] == model_size and meta["label"] == row.condition
                and meta["run_label"] == row.run_label and meta["prompt_index"] == row.prompt_index
                and meta["prompt_sha256"] == row.expected_prompt_sha == row.prompt_sha256
                and meta["t_request_start_ns"] == row.t_request_start_ns
                and meta["t_request_end_ns"] == row.t_request_end_ns and meta["n_predict"] == row.n_predict):
            raise ValueError(f"Trial metadata mismatch: {path}")
    validate_sets(frame)
    frame[FEATURES[0]] = frame["core_power.throttle__mean_rate"] / frame["cycles__mean_rate"]
    if not np.isfinite(frame[list(FEATURES)]).all().all() or (frame[list(FEATURES)] <= 0).any().any():
        raise ValueError("Positive finite outcomes required; zero outcomes need a different model")
    start = pd.to_datetime(frame.t_request_start_ns, unit="ns", utc=True).dt.tz_convert("America/Chicago")
    end = pd.to_datetime(frame.t_request_end_ns, unit="ns", utc=True).dt.tz_convert("America/Chicago")
    if start.isna().any() or (end <= start).any():
        raise ValueError("Invalid request timestamps")
    frame["day"] = start.dt.strftime("%Y-%m-%d")
    frame["started_local"] = start.astype(str)
    frame["crosses_midnight"] = start.dt.date != end.dt.date
    excluded = pd.DataFrame(final["excluded_runs"])
    tokenizer_metadata = dict(repository=TOKENIZER_REPO, revision=TOKENIZER_REVISION,
                              sha256=TOKENIZER_SHA256, file=str(tokenizer_path.relative_to(root)),
                              convention="instructions only; BOS included; no chat template",
                              caveat="Counting tokenizer; matching revision and equivalence to each inference GGUF tokenizer not independently verified")
    return frame, prompt_table, provenance, pd.DataFrame([dict(path=k, sha256=v) for k, v in sources.items()]), excluded, tokenizer_metadata


def matched_rounds(trials, feature):
    """Equal prompt weight per set; E/N matching within node, batch and round."""
    en = trials.loc[trials.condition.isin(["emotional", "neutral"])].copy()
    en["log_value"] = np.log(en[feature])
    sets = en.groupby(["node", "batch", "round", "round_id", "set_id", "condition"], sort=True).agg(
        mean_log=("log_value", "mean"), mean_value=(feature, "mean"), mean_tokens=("n_tokens", "mean"),
        n_prompts=("prompt_index", "size"), order_in_round=("order_in_round", "first"),
        started_ns=("t_request_start_ns", "min")).reset_index()
    rows, unmatched = [], []
    for (node, batch, rnd), cell in sets.groupby(["node", "batch", "round"], sort=True):
        indexed = cell.set_index("condition")
        if not {"emotional", "neutral"} <= set(indexed.index):
            unmatched.extend(cell.assign(reason="no complete E/N counterpart in this round").to_dict("records"))
            continue
        e, n = indexed.loc["emotional"], indexed.loc["neutral"]
        raw = en.loc[en.round_id == e.round_id]
        ev = raw.loc[raw.condition == "emotional", feature].to_numpy(float)
        nv = raw.loc[raw.condition == "neutral", feature].to_numpy(float)
        theta = float(((ev[:, None] > nv).sum() + .5 * (ev[:, None] == nv).sum()) / (len(ev) * len(nv)))
        rows.append(dict(node=node, batch=batch, round=rnd, round_id=e.round_id, feature=feature,
                         E_set=e.set_id, N_set=n.set_id, E_log=e.mean_log, N_log=n.mean_log,
                         log_gap=e.mean_log - n.mean_log, theta=theta, cross_pairs=len(ev) * len(nv),
                         E_order=e.order_in_round, N_order=n.order_in_round,
                         started_ns=min(e.started_ns, n.started_ns)))
    rounds = pd.DataFrame(rows)
    if rounds.empty:
        raise ValueError("No complete matched E/N rounds")
    return sets, rounds, pd.DataFrame(unmatched, columns=[*sets.columns, "reason"])


def node_weights(rounds):
    counts = rounds.groupby("node").round_id.transform("size").to_numpy(float)
    return 1 / (rounds.node.nunique() * counts)


def whole_set_test(values, weights, alternative="greater", repeats=199999, seed=42, exact_limit=22):
    """Sign flips of entire E/N packets within rounds, conditional on MP slots.

    This is a sharp-null randomization test conditional on completed rounds,
    recorded allocations, no carryover/interference, and noninformative stopping.
    It does not permute any individual prompt measurement.
    """
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    if len(values) == 0 or values.shape != weights.shape or not np.isclose(weights.sum(), 1):
        raise ValueError("Nonempty values and normalized weights required")
    if alternative not in ("greater", "two-sided"):
        raise ValueError("Use greater or two-sided")
    terms = values * weights
    observed = terms.sum()
    extreme = lambda x: x >= observed - 1e-12 if alternative == "greater" else np.abs(x) >= abs(observed) - 1e-12
    exact = len(values) <= exact_limit
    if exact:
        distribution = np.array([0.])
        for term in terms:
            distribution = np.concatenate([distribution + term, distribution - term])
        exceedances = int(extreme(distribution).sum())
        total = len(distribution)
        p = exceedances / total
    else:
        rng = np.random.default_rng(seed)
        exceedances = 0
        for start in range(0, repeats, 4096):
            count = min(4096, repeats - start)
            signs = 2 * rng.integers(0, 2, size=(count, len(values)), dtype=np.int8) - 1
            exceedances += int(extreme(signs @ terms).sum())
        total = repeats
        p = (exceedances + 1) / (total + 1)
    low = 0 if exceedances == 0 else float(stats.beta.ppf(.025, exceedances, total - exceedances + 1))
    high = 1 if exceedances == total else float(stats.beta.ppf(.975, exceedances + 1, total - exceedances))
    return dict(p=p, exact=exact, assignments=total, alternative=alternative,
                mc_se=0. if exact else float(np.sqrt(p * (1 - p) / (total + 1))),
                p_mc_low=p if exact else low, p_mc_high=p if exact else high)


def conditional_interval(rounds, column, repeats=19999, seed=42):
    """Resample whole paired rounds within each fixed node (not new nodes/texts)."""
    rng = np.random.default_rng(seed)
    estimates = np.zeros(repeats)
    for _, cell in rounds.groupby("node", sort=True):
        values = cell[column].to_numpy(float)
        draws = rng.integers(0, len(values), size=(repeats, len(values)))
        estimates += values[draws].mean(axis=1) / rounds.node.nunique()
    return tuple(np.quantile(estimates, [.025, .975]))


def primary_report(trials, permutations=199999, bootstraps=19999, seed=42):
    reports, all_rounds, all_sets, all_unmatched = [], [], [], []
    for feature in FEATURES:
        sets, rounds, unmatched = matched_rounds(trials, feature)
        weights = node_weights(rounds)
        gap = float(weights @ rounds.log_gap)
        theta = float(weights @ rounds.theta)
        gap_test = whole_set_test(rounds.log_gap, weights, "two-sided", permutations, seed)
        theta_test = whole_set_test(rounds.theta - .5, weights, "greater", permutations, seed)
        gl, gh = conditional_interval(rounds, "log_gap", bootstraps, seed)
        tl, th = conditional_interval(rounds, "theta", bootstraps, seed)
        reports.append(dict(feature=feature, label=LABELS[feature], log_gap=gap,
                            pct_gap=100 * np.expm1(gap), pct_low=100 * np.expm1(gl), pct_high=100 * np.expm1(gh),
                            theta=theta, theta_low=tl, theta_high=th, theta_p=theta_test["p"],
                            theta_exact=theta_test["exact"], theta_mc_se=theta_test["mc_se"],
                            theta_assignments=theta_test["assignments"],
                            gap_p=gap_test["p"], gap_p_bonferroni=min(1., 2 * gap_test["p"]),
                            gap_exact=gap_test["exact"], gap_mc_se=gap_test["mc_se"],
                            gap_p_mc_low=gap_test["p_mc_low"], gap_p_mc_high=gap_test["p_mc_high"],
                            n_rounds=len(rounds), n_nodes=rounds.node.nunique(),
                            n_cross_pairs=int(rounds.cross_pairs.sum()),
                            n_unmatched_sets=len(unmatched),
                            interval_scope="paired rounds within fixed nodes; fixed 20 prompts/condition"))
        all_rounds.append(rounds)
        all_sets.append(sets.assign(feature=feature))
        all_unmatched.append(unmatched.assign(feature=feature))
    return pd.DataFrame(reports), pd.concat(all_rounds), pd.concat(all_sets), pd.concat(all_unmatched)


def robustness(trials):
    """Descriptive omissions; no new significance tests selected by outcome."""
    subsets = {"All data": trials}
    for node in sorted(trials.node.unique()):
        subsets[f"Without node {node}"] = trials.loc[trials.node != node]
    prompts = trials.loc[trials.condition.isin(["emotional", "neutral"]), ["condition", "prompt_id", "prompt_index"]].drop_duplicates()
    for row in prompts.itertuples(index=False):
        subsets[f"Without {row.condition} prompt {row.prompt_index}"] = trials.loc[trials.prompt_id != row.prompt_id]
    rows = []
    for name, frame in subsets.items():
        for feature in FEATURES:
            _, rounds, _ = matched_rounds(frame, feature)
            w = node_weights(rounds)
            rows.append(dict(subset=name, feature=feature, label=LABELS[feature], n_nodes=rounds.node.nunique(),
                             n_rounds=len(rounds), pct_gap=100 * np.expm1(w @ rounds.log_gap), theta=w @ rounds.theta))
    return pd.DataFrame(rows)


def prompt_models(trials):
    """Supporting REML models with crossed prompts, sets and paired rounds.

    Nodes are fixed adjustments (only three nodes); one batch is selected.
    Approximate Wald intervals are withheld for failed/invalid covariance fits.
    """
    import statsmodels.formula.api as smf
    rows, coefficients, attempts, residuals = [], [], [], []
    en = trials.loc[trials.condition.isin(["emotional", "neutral"])].copy()
    en["E"] = en.condition.eq("emotional").astype(int)
    en["all_data"] = "one_crossed_group"
    center = en[["prompt_id", "n_tokens"]].drop_duplicates().n_tokens.mean()
    en["tokens100"] = (en.n_tokens - center) / 100
    en["position_centered"] = en.prompt_index - 9.5
    en["order_centered"] = en.order_in_round - 2
    specifications = {
        "unadjusted": "z ~ E + C(node) + order_centered",
        "input length": "z ~ E + C(node) + order_centered + tokens100",
        "input length + position": "z ~ E + C(node) + order_centered + tokens100 + position_centered",
    }
    for feature in FEATURES:
        data = en.copy()
        log_y = np.log(data[feature])
        center_y, scale_y = float(log_y.mean()), float(log_y.std(ddof=0))
        if scale_y <= 0:
            raise ValueError("Constant outcome cannot be fitted")
        data["z"] = (log_y - center_y) / scale_y
        for name, formula in specifications.items():
            model = smf.mixedlm(formula, data, groups="all_data", re_formula="0", use_sparse=True,
                                vc_formula={"condition_set": "0 + C(set_id)",
                                            "paired_round": "0 + C(round_id)",
                                            "prompt_text": "0 + C(prompt_id)"})
            fitted = None
            for method in ("powell", "lbfgs"):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    try:
                        candidate = model.fit(reml=True, method=method, maxiter=600, disp=False)
                        messages = "; ".join(dict.fromkeys(str(w.message) for w in caught))
                        attempts.append(dict(feature=feature, specification=name, optimizer=method,
                                             converged=bool(candidate.converged), warnings=messages))
                        fitted = candidate
                    except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
                        attempts.append(dict(feature=feature, specification=name, optimizer=method,
                                             converged=False, warnings=str(exc)))
                if fitted is not None and fitted.converged:
                    break
            if fitted is None:
                rows.append(dict(feature=feature, label=LABELS[feature], specification=name,
                                 converged=False, valid_wald=False, pct_gap=np.nan, pct_low=np.nan, pct_high=np.nan))
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cov = fitted.cov_params().loc[fitted.fe_params.index, fitted.fe_params.index].to_numpy()
            valid = bool(fitted.converged and np.isfinite(cov).all() and np.linalg.eigvalsh(cov).min() > 0)
            beta = float(fitted.fe_params["E"] * scale_y)
            se = float(np.sqrt(cov[list(fitted.fe_params.index).index("E"), list(fitted.fe_params.index).index("E")]) * scale_y) if valid else np.nan
            row = dict(feature=feature, label=LABELS[feature], specification=name, converged=bool(fitted.converged),
                       valid_wald=valid, log_gap=beta, pct_gap=100 * np.expm1(beta),
                       pct_low=100 * np.expm1(beta - 1.96 * se), pct_high=100 * np.expm1(beta + 1.96 * se),
                       p_wald_approx=2 * stats.norm.sf(abs(beta / se)) if valid else np.nan,
                       n_trials=len(data), n_prompt_texts=data.prompt_id.nunique(),
                       interval_scope="approximate model-based Wald; three fixed observed nodes")
            for component, variance in zip(fitted.model.exog_vc.names, fitted.vcomp):
                row[component + "_variance_log"] = float(variance * scale_y ** 2)
            row["residual_variance_log"] = float(fitted.scale * scale_y ** 2)
            rows.append(row)
            for i, (term, value) in enumerate(fitted.fe_params.items()):
                coefficients.append(dict(feature=feature, specification=name, term=term,
                                         coefficient_log=float(value * scale_y),
                                         se_log=float(np.sqrt(cov[i, i]) * scale_y) if valid else np.nan))
            # Compute BLUPs directly: statsmodels' sparse crossed-effect
            # fittedvalues accessor cannot handle this variance-only setup.
            fixed = fitted.model.exog @ fitted.fe_params.to_numpy()
            matrices = [component[0] for component in fitted.model.exog_vc.mats]
            design = hstack(matrices, format="csr")
            variance = np.concatenate([np.full(matrix.shape[1], max(0., value))
                                       for matrix, value in zip(matrices, fitted.vcomp)])
            weighted = design.multiply(np.sqrt(variance)).tocsr()
            covariance = (weighted.T @ weighted).toarray() / fitted.scale + np.eye(weighted.shape[1])
            rhs = np.asarray(weighted.T @ (data.z.to_numpy() - fixed)).ravel() / fitted.scale
            conditional = fixed + weighted @ cho_solve(cho_factor(covariance, lower=True), rhs)
            residuals.append(data[["node", "set_id", "round_id", "prompt_id", "prompt_index", "condition", "n_tokens"]].assign(
                feature=feature, specification=name, fitted_log=conditional * scale_y + center_y,
                residual_log=(data.z.to_numpy() - conditional) * scale_y))
    return pd.DataFrame(rows), pd.DataFrame(coefficients), pd.DataFrame(attempts), pd.concat(residuals, ignore_index=True) if residuals else pd.DataFrame()
