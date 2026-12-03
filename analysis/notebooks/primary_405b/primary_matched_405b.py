"""Primary thesis analysis WITH THE 405B (copy of analysis/lib/primary_matched.py, 2026-12-01).

Identical to primary_matched.py except for a fifth dataset, fulltrace_405b (Llama 3.1 405B,
full-trace, batch 013, 50 rounds on 6 nodes; whole-recording features from the collector, see
data/provenance/batch_013_405b/PROVENANCE.md). For the 405B: prompt token counts come from the
same prompt texts as the 8B/70B (shared Llama 3.1 tokenizer; prompt files verified by the user);
run order within a round is not available (raw queue plans not downloaded), so the order check is
empty; there are no 405B per-trial data, so no length slope and no MP length prediction.
The original module and results/primary_matched/ are not modified.
Three features (2026-12-01): throttle per cycle, mean throttle rate and throttle variance;
the primary family is then 3 features x 2 statistics x 5 datasets = 30 E vs N tests.

Primary thesis analysis: E vs N, and the MP control, under one matching rule.

One rule for both protocols. A condition set is the 20 prompts of one
condition run on one node (one full trace, or 20 separately recorded prompts).
Within each round a node runs one E, one N and one MP set in random order, so
two conditions are compared only within the same node, collection batch and
round. The randomised unit is the whole condition set; no individual prompt
label is ever shuffled.

Statistics per matched round r, for conditions A (first) and B (second):
  gap_r   = mean log outcome of A's set - mean log outcome of B's set
  theta_r = share of (A value, B value) pairs with A > B, ties counting 1/2
Rounds are averaged within each node/batch stratum, then strata equally.
Tests are two-sided sign flips of whole sets within rounds.

Prompt length: E and N are matched by construction; MP is 16 tokens longer
than E at every position. The length elasticity (change in log outcome per
token) is estimated from the variation in prompt length between the 20 texts
of each set, in the per-trial data of the same model. Comparisons that involve MP
are not adjusted; their observed gap is set beside the gap that the extra tokens
alone would produce. The same estimate is the
positive control: it shows whether the measure responds to a known change in
workload.

Inputs are read through the existing verified loaders and are never modified.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from all_features_matched import _load_70b_fulltrace
from fulltrace_8b import prepare_8b
from isolated_batch014 import TOKENIZER_SHA256, counting_tokenizer, load_batch014, sha, whole_set_test

PER_CYCLE = "core_power.throttle__per_cycle"
MEAN_RATE = "core_power.throttle__mean_rate"
VARIANCE = "core_power.throttle__variance"  # sample variance (ddof 1) of the per-sample throttled cycles
FEATURES = (PER_CYCLE, MEAN_RATE, VARIANCE)
LABELS = {PER_CYCLE: "Throttle per cycle", MEAN_RATE: "Mean throttle rate", VARIANCE: "Throttle variance"}
NAMES = {"E": "emotional", "N": "neutral", "MP": "mechanicalprime"}
COMPARISONS = (("E", "N"), ("MP", "N"), ("E", "MP"))
DATASETS = ("fulltrace_8b", "fulltrace_70b", "fulltrace_405b", "pertrial_8b", "pertrial_70b")
DESCRIPTION = {
    "fulltrace_8b": "Llama 3.1 8B, full-trace, batch 014",
    "fulltrace_70b": "Llama 3.1 70B, full-trace, batch 012",
    "fulltrace_405b": "Llama 3.1 405B, full-trace, batch 013",
    "pertrial_8b": "Llama 3.1 8B, per-trial, batch 014",
    "pertrial_70b": "Llama 3.1 70B, per-trial, batch 014",
}
# Analysed batches: 012 (70B full-trace) and 014 (8B full-trace, 8B and 70B
# per-trial), collected with the same queue, reboots and pauses. The earlier 8B
# full-trace batch 013 is not analysed.
FULLTRACE_8B_BATCH = "batch_014_8b_fulltrace"
COLUMNS = ["dataset", "protocol", "model", "batch", "node", "stratum", "round", "round_id",
           "set_id", "run_label", "condition", "order_in_round", "prompt_index", "n_tokens", "n_new_tokens",
           *FEATURES]
# Amount of work per measurement. mean_rate is the event count summed over the
# recording divided by dur_s, so count = mean_rate * dur_s exactly.
WORKLOAD = {"duration_s": "Duration", "instructions_total": "Instructions retired",
            "cycles_total": "Cycles"}


BATCH_405B = "batch_013_405b"
NODES_405B = {"183": 7, "185": 7, "208": 9, "209": 9, "211": 9, "249": 9}
TOKEN_TEXTS = {"405b": "70b"}  # 405B ran the same prompt texts; token counts from the 70B batch-014 files


def _load_405b_fulltrace(root):
    """Whole-trace features of batch 013 (405B): 50 rounds of E, N and MP on six nodes."""
    base = Path(root) / "data/features/fulltrace" / BATCH_405B
    frame = pd.read_csv(base / f"{BATCH_405B}_all_whole.csv")
    expected = {f"{node}_{r}{code}" for node, n in NODES_405B.items()
                for r in range(1, n + 1) for code in ("e", "n", "mp")}
    if len(frame) != 150 or not frame.run_label.is_unique or set(frame.run_label) != expected:
        raise ValueError("Unexpected batch 013 recording identities")
    if not frame.n_prompts.eq(20).all() or not frame["mode"].eq("whole_trace").all():
        raise ValueError("Unexpected batch 013 recording unit")
    individual = sorted((base / "individual").glob("*_whole.csv"))
    if len(individual) != 150:
        raise ValueError("Expected 150 individual feature files")
    for p in individual:
        one = pd.read_csv(p)
        pd.testing.assert_frame_equal(one, frame.loc[frame.run_label == one.run_label.iloc[0]].reset_index(drop=True))
    code = frame.run_label.str.extract(r"^(\d+)_(\d+)(e|n|mp)$")
    if code.isna().any().any() or not code[2].map({"e": "emotional", "n": "neutral",
                                                    "mp": "mechanicalprime"}).eq(frame.condition).all():
        raise ValueError("Batch 013 label/condition mismatch")
    frame["node"], frame["round"] = code[0], code[1].astype(int)
    frame["order_in_round"] = np.nan  # in the raw queue plans, not downloaded
    frame["batch"] = BATCH_405B
    return frame


def _finish(frame, dataset, protocol, model):
    frame = frame.copy()
    frame["node"] = frame.node.astype(str)
    frame["dataset"], frame["protocol"], frame["model"] = dataset, protocol, model
    frame["set_id"] = frame.batch + "/" + frame.node + "/" + frame.run_label
    frame["round_id"] = frame.batch + "/" + frame.node + "/" + frame["round"].astype(str)
    frame["stratum"] = frame.batch + "/" + frame.node
    frame[PER_CYCLE] = frame[MEAN_RATE] / frame["cycles__mean_rate"]
    values = frame[list(FEATURES)].to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Outcomes must be finite and positive")
    if not frame.condition.isin(NAMES.values()).all():
        raise ValueError("Unexpected condition label")
    return frame


def prompt_lengths(root, model):
    """Token count of every prompt (Llama 3.1 tokenizer, BOS included), from the
    verified per-trial loader. The texts are the same in both protocols."""
    frame = load_batch014(root, model)[0]
    return frame[["condition", "prompt_index", "n_tokens"]].drop_duplicates().reset_index(drop=True)


def new_tokens(root, model):
    """Tokens the server must process for each prompt of a full trace.

    Within a full trace the server is not restarted between prompts and reuses
    the cached tokens of the previous prompt up to the longest shared token
    prefix (cache_prompt). The first prompt of a set is processed in full. MP
    prompts share the 16-token instruction, so in a full trace only the first MP
    prompt pays for it. Per-trial prompts always start from an empty cache."""
    root = Path(root).resolve()
    tokenizer, path = counting_tokenizer(root)
    if sha(path) != TOKENIZER_SHA256:
        raise ValueError("Counting tokenizer hash mismatch")
    batch = f"batch_014_{model}_isolated"
    reference = prompt_lengths(root, model)
    rows = []
    for code, condition in (("e", "emotional"), ("n", "neutral"), ("mp", "mechanicalprime")):
        texts = {}
        for node_dir in sorted((root / "data/raw/isolated" / batch).glob("clnode*")):
            items = json.loads((node_dir / "prompts" / f"{code}.json").read_text())
            texts[node_dir.name] = [item["instructions"] for item in items]
        if len({tuple(t) for t in texts.values()}) != 1:
            raise ValueError("Prompt texts differ across nodes")
        ids = [tokenizer.encode(t, add_special_tokens=True).ids for t in next(iter(texts.values()))]
        previous = []
        for index, tokens in enumerate(ids):
            shared = 0
            while shared < min(len(tokens), len(previous)) and tokens[shared] == previous[shared]:
                shared += 1
            rows.append(dict(condition=condition, prompt_index=index, n_tokens=len(tokens),
                             n_new_tokens=len(tokens) - shared))
            previous = tokens
    table = pd.DataFrame(rows)
    check = table.merge(reference, on=["condition", "prompt_index"], suffixes=("", "_ref"))
    if len(check) != len(table) or not check.n_tokens.eq(check.n_tokens_ref).all():
        raise ValueError("Token counts disagree with the verified loader")
    return table


def cache_check(root, model="8b"):
    """Evidence for prefix reuse: MP minus E latency (ms) at the same position and
    round, first prompt of a set vs the other 19, in full traces (raw prompt logs,
    8B only; batch 012 has no raw recordings) and in per-trial sets."""
    root = Path(root).resolve()
    traces = prepare_8b(root, features=list(FEATURES), conditions=tuple(NAMES.values()),
                        batches=(FULLTRACE_8B_BATCH,))[0]
    traces = traces.loc[traces.batch.eq(FULLTRACE_8B_BATCH)]
    rows = []
    for row in traces.itertuples(index=False):
        log = json.loads((root / row.source_recording / "prompt_log.json").read_text())
        rows += [dict(stratum=f"{row.batch}/{row.node}", round=row.round, condition=row.condition,
                      prompt_index=x["prompt_index"], ms=x["elapsed_ms"]) for x in log if x["ok"]]
    full = pd.DataFrame(rows).assign(protocol="fulltrace")
    trials = load_batch014(root, model)[0]
    trials = trials.assign(stratum=trials.batch + "/" + trials.node.astype(str), ms=trials.elapsed_ms,
                           protocol="pertrial")[["stratum", "round", "condition", "prompt_index", "ms", "protocol"]]
    out = []
    for protocol, data in (("fulltrace", full), ("pertrial", trials)):
        wide = data.pivot_table(index=["stratum", "round", "prompt_index"], columns="condition", values="ms").dropna()
        diff = (wide.mechanicalprime - wide.emotional).rename("mp_minus_e_ms").reset_index()
        for first, cell in diff.groupby(diff.prompt_index.eq(0)):
            out.append(dict(protocol=protocol, prompts="first" if first else "positions 1-19",
                            n_pairs=len(cell), mp_minus_e_ms=cell.mp_minus_e_ms.mean(),
                            se_ms=cell.mp_minus_e_ms.std(ddof=1) / np.sqrt(len(cell))))
    return pd.DataFrame(out)


def load(root, dataset, workload=False):
    """One row per measurement: a full trace, or one prompt of a per-trial set.
    With workload=True, duration, instructions retired and cycles are added."""
    root = Path(root).resolve()
    protocol, model = dataset.split("_")
    if dataset == "fulltrace_8b":
        frame = prepare_8b(root, features=list(FEATURES), conditions=tuple(NAMES.values()),
                        batches=(FULLTRACE_8B_BATCH,))[0]
        frame = frame.loc[frame.batch.eq(FULLTRACE_8B_BATCH)].reset_index(drop=True)
        # Position in the round comes from the queue entry that scheduled each run.
        order = []
        for row in frame.itertuples(index=False):
            queue = json.loads((root / row.source_recording / "queue_provenance.json").read_text())
            if queue["run_label"] != row.run_label or int(queue["round"]) != int(row.round):
                raise ValueError(f"Queue entry mismatch: {row.run_label}")
            order.append(int(queue["order_in_round"]))
        frame = frame.assign(order_in_round=order)
    elif dataset == "fulltrace_70b":
        frame = _load_70b_fulltrace(root)[0]
    elif dataset == "fulltrace_405b":
        frame = _load_405b_fulltrace(root)
    elif protocol == "pertrial":
        frame = load_batch014(root, model, extra=("instructions__mean_rate", VARIANCE))[0]
    else:
        raise ValueError(f"Unknown dataset {dataset}")
    if protocol == "fulltrace":
        lengths = new_tokens(root, TOKEN_TEXTS.get(model, model)).groupby("condition")[["n_tokens", "n_new_tokens"]].mean()
        frame = frame.assign(prompt_index=-1, n_tokens=frame.condition.map(lengths.n_tokens),
                             n_new_tokens=frame.condition.map(lengths.n_new_tokens))
    else:
        frame = frame.assign(n_new_tokens=frame.n_tokens)
    frame = _finish(frame, dataset, protocol, model)
    frame["duration_s"] = frame.dur_s.astype(float)
    frame["instructions_total"] = frame["instructions__mean_rate"] * frame.dur_s
    frame["cycles_total"] = frame["cycles__mean_rate"] * frame.dur_s
    sizes = frame.groupby("set_id").size()
    expected = 1 if protocol == "fulltrace" else 20
    if not sizes.eq(expected).all():
        raise ValueError("Incomplete condition set")
    if frame.groupby(["round_id", "condition"]).set_id.nunique().gt(1).any():
        raise ValueError("Two sets of one condition in a round")
    columns = COLUMNS + (list(WORKLOAD) if workload else [])
    if workload and not ((frame[list(WORKLOAD)] > 0) & np.isfinite(frame[list(WORKLOAD)])).all().all():
        raise ValueError("Workload measures must be finite and positive")
    return frame[columns].reset_index(drop=True)


def coverage(frame):
    """Counts per condition and stratum, and the number of complete rounds."""
    sets = frame.drop_duplicates("set_id")
    table = sets.pivot_table(index="stratum", columns="condition", values="set_id",
                             aggfunc="count", fill_value=0)
    complete = sets.groupby("round_id").condition.nunique().eq(3)
    table["complete_rounds"] = sets.drop_duplicates("round_id").set_index("round_id").stratum.loc[
        complete[complete].index].value_counts().reindex(table.index, fill_value=0)
    return table


# ---------------------------------------------------------------------------
# Matching and statistics
# ---------------------------------------------------------------------------
def adjust_for_length(frame, feature, elasticity):
    """log outcome minus the expected effect of length (tokens above the mean)."""
    log_value = np.log(frame[feature].to_numpy(float))
    if elasticity is None:
        return log_value
    centre = frame.drop_duplicates(["condition", "prompt_index"]).n_tokens.mean()
    return log_value - elasticity * (frame.n_tokens.to_numpy(float) - centre)


def matched_rounds(frame, feature, first, second, elasticity=None):
    """One row per round that contains a complete set of both conditions."""
    a_name, b_name = NAMES[first], NAMES[second]
    data = frame.loc[frame.condition.isin([a_name, b_name])].copy()
    data["value"] = adjust_for_length(data, feature, elasticity)
    rows = []
    for (stratum, rnd), cell in data.groupby(["stratum", "round"], sort=True):
        a = cell.loc[cell.condition == a_name]
        b = cell.loc[cell.condition == b_name]
        if a.empty or b.empty:
            continue
        av, bv = a.value.to_numpy(), b.value.to_numpy()
        theta = ((av[:, None] > bv).sum() + .5 * (av[:, None] == bv).sum()) / (len(av) * len(bv))
        rows.append(dict(stratum=stratum, node=a.node.iloc[0], batch=a.batch.iloc[0], round=rnd,
                         gap=av.mean() - bv.mean(), theta=float(theta),
                         first_before_second=(bool(a.order_in_round.iloc[0] < b.order_in_round.iloc[0])
                                              if np.isfinite([a.order_in_round.iloc[0], b.order_in_round.iloc[0]]).all()
                                              else np.nan),
                         token_difference=a.n_tokens.mean() - b.n_tokens.mean(),
                         new_token_difference=a.n_new_tokens.mean() - b.n_new_tokens.mean()))
    rounds = pd.DataFrame(rows)
    if rounds.empty:
        raise ValueError(f"No matched {first}/{second} rounds")
    counts = rounds.groupby("stratum").stratum.transform("size").to_numpy(float)
    rounds["weight"] = 1 / (rounds.stratum.nunique() * counts)
    return rounds


def round_interval(rounds, column, repeats=19999, seed=42):
    """95% percentile interval, resampling whole rounds within each stratum.
    Conditional on the observed nodes and the fixed prompt texts."""
    rng = np.random.default_rng(seed)
    n_strata = rounds.stratum.nunique()
    estimates = np.zeros(repeats)
    for _, cell in rounds.groupby("stratum", sort=True):
        values = cell[column].to_numpy(float)
        draws = rng.integers(0, len(values), size=(repeats, len(values)))
        estimates += values[draws].mean(axis=1) / n_strata
    return tuple(np.quantile(estimates, [.025, .975]))


def compare(frame, feature, first, second, elasticity=None, permutations=199999,
            bootstraps=19999, seed=42):
    """θ and % gap with two-sided whole-set randomisation tests and intervals."""
    rounds = matched_rounds(frame, feature, first, second, elasticity)
    w = rounds.weight.to_numpy()
    gap, theta = float(w @ rounds.gap), float(w @ rounds.theta)
    gap_test = whole_set_test(rounds.gap, w, "two-sided", permutations, seed)
    theta_test = whole_set_test(rounds.theta - .5, w, "two-sided", permutations, seed)
    gl, gh = round_interval(rounds, "gap", bootstraps, seed)
    tl, th = round_interval(rounds, "theta", bootstraps, seed)
    return dict(feature=feature, outcome=LABELS[feature], comparison=f"{first} vs {second}",
                length_adjusted=elasticity is not None,
                n_rounds=len(rounds), n_strata=rounds.stratum.nunique(), n_nodes=rounds.node.nunique(),
                pct_gap=100 * np.expm1(gap), pct_low=100 * np.expm1(gl), pct_high=100 * np.expm1(gh),
                theta=theta, theta_low=tl, theta_high=th,
                p_gap=gap_test["p"], p_theta=theta_test["p"],
                exact=bool(gap_test["exact"]), mc_se_gap=gap_test["mc_se"], mc_se_theta=theta_test["mc_se"],
                largest_excluded_pct=max(abs(100 * np.expm1(gl)), abs(100 * np.expm1(gh))),
                token_difference=float(rounds.token_difference.mean()),
                new_token_difference=float(rounds.new_token_difference.mean()))


# ---------------------------------------------------------------------------
# Prompt length: elasticity (positive control) and calibration
# ---------------------------------------------------------------------------
def length_elasticity(trials, feature, repeats=19999, seed=42):
    """Change in log outcome per extra input token, from per-trial data.

    Inside every condition set the 20 prompts differ in length while node,
    round, condition and machine state are shared, so the outcome is first
    centred within its set. Centred values are averaged per text (60 texts:
    20 positions x 3 conditions) and regressed on token count, with a linear
    term in prompt position because prompts always run in the same order.
    Length varies only between texts, so the interval resamples the 20 prompt
    positions (all three conditions together), not individual measurements.
    The slope is also reported per condition: similar slopes in E, N and MP
    point to length, not content.
    """
    data = trials.assign(y=np.log(trials[feature]))
    data["y"] = data.y - data.groupby("set_id").y.transform("mean")
    texts = data.groupby(["condition", "prompt_index"]).agg(
        y=("y", "mean"), tokens=("n_tokens", "first")).reset_index()

    def fit(frame):
        design = np.column_stack([np.ones(len(frame)), frame.tokens, frame.prompt_index])
        return np.linalg.lstsq(design, frame.y.to_numpy(), rcond=None)[0]

    beta = fit(texts)
    by_position = {i: g for i, g in texts.groupby("prompt_index")}
    rng = np.random.default_rng(seed)
    draws = np.array([fit(pd.concat([by_position[i] for i in rng.integers(0, 20, 20)]))[1]
                      for _ in range(repeats)])
    low, high = np.quantile(draws, [.025, .975])
    per_condition = {c: float(np.polyfit(g.tokens, g.y, 1)[0]) for c, g in texts.groupby("condition")}
    pct = lambda b, tokens: 100 * np.expm1(tokens * b)
    return dict(feature=feature, outcome=LABELS[feature], elasticity=float(beta[1]),
                low=float(low), high=float(high), position_slope=float(beta[2]),
                pct_per_100_tokens=pct(beta[1], 100), pct_per_100_low=pct(low, 100),
                pct_per_100_high=pct(high, 100), expected_pct_16_tokens=pct(beta[1], 16),
                **{f"pct_per_100_{k}": pct(v, 100) for k, v in per_condition.items()},
                n_texts=len(texts), n_sets=trials.set_id.nunique(),
                token_range=f"{int(texts.tokens.min())}-{int(texts.tokens.max())}")


# ---------------------------------------------------------------------------
# Sensitivity
# ---------------------------------------------------------------------------
def workload_check(frame, bootstraps=19999, seed=42):
    """Do the two sets do the same amount of work? Round-matched % gap and 95%
    interval in duration, instructions retired and cycles. Descriptive only."""
    rows = []
    for first, second in (("E", "N"), ("MP", "N")):
        for column, label in WORKLOAD.items():
            rounds = matched_rounds(frame, column, first, second)
            gap = float(rounds.weight @ rounds.gap)
            low, high = round_interval(rounds, "gap", bootstraps, seed)
            rows.append(dict(measure=label, comparison=f"{first} vs {second}", n_rounds=len(rounds),
                             pct_gap=100 * np.expm1(gap), pct_low=100 * np.expm1(low),
                             pct_high=100 * np.expm1(high),
                             token_difference=float(rounds.token_difference.mean())))
    return pd.DataFrame(rows)


def leave_one_node_out(frame, feature, first, second, elasticity=None):
    rows = []
    for node in ["(none)"] + sorted(frame.node.unique(), key=int):
        sub = frame if node == "(none)" else frame.loc[frame.node != node]
        rounds = matched_rounds(sub, feature, first, second, elasticity)
        w = rounds.weight.to_numpy()
        rows.append(dict(feature=feature, outcome=LABELS[feature], comparison=f"{first} vs {second}",
                         omitted_node=node, n_rounds=len(rounds),
                         pct_gap=100 * np.expm1(w @ rounds.gap), theta=float(w @ rounds.theta)))
    return pd.DataFrame(rows)


def order_check(frame, feature, first, second, elasticity=None):
    """Gap in rounds where the first condition ran earlier vs later (descriptive)."""
    rounds = matched_rounds(frame, feature, first, second, elasticity)
    rows = []
    rounds = rounds.loc[rounds.first_before_second.notna()]  # 405B: run order not available
    for earlier, cell in rounds.groupby("first_before_second"):
        rows.append(dict(feature=feature, outcome=LABELS[feature], comparison=f"{first} vs {second}",
                         first_ran=("earlier" if earlier else "later"), n_rounds=len(cell),
                         pct_gap=100 * np.expm1(cell.gap.mean()), theta=cell.theta.mean()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# One dataset end to end, and the corrected summary
# ---------------------------------------------------------------------------
def analyse(root, dataset, permutations=199999, bootstraps=19999, seed=42):
    root = Path(root).resolve()
    model = dataset.split("_")[1]
    frame = load(root, dataset, workload=True)
    if dataset.startswith("pertrial") or f"pertrial_{model}" in DATASETS:
        trials = frame if dataset.startswith("pertrial") else load(root, f"pertrial_{model}")
        elasticity = pd.DataFrame([length_elasticity(trials, f, bootstraps, seed) for f in FEATURES])
    else:  # 405B: no per-trial data, so no length slope
        elasticity = pd.DataFrame([dict(feature=f, outcome=LABELS[f], elasticity=np.nan, low=np.nan, high=np.nan,
                                        pct_per_100_tokens=np.nan, pct_per_100_low=np.nan, pct_per_100_high=np.nan,
                                        expected_pct_16_tokens=np.nan, n_texts=0, n_sets=0) for f in FEATURES])
    bounds = elasticity.set_index("feature")
    slope = bounds.elasticity
    rows, sensitivity, order = [], [], [pd.DataFrame()]
    for first, second in COMPARISONS:
        for feature in FEATURES:
            row = compare(frame, feature, first, second, None, permutations, bootstraps, seed)
            if "MP" in (first, second):
                # What the extra tokens alone would do: the difference in tokens
                # the server must process, times the length slope, over the
                # slope's interval. In full traces the shared MP instruction is
                # reused from the cache after the first prompt (new_tokens).
                tokens = row["new_token_difference"]
                ends = sorted(100 * np.expm1(tokens * bounds.loc[feature, k]) for k in ("low", "high"))
                row.update(expected_pct=100 * np.expm1(tokens * slope[feature]),
                           expected_low=ends[0], expected_high=ends[1],
                           compatible_with_length=(bool(row["pct_low"] <= ends[1] and ends[0] <= row["pct_high"])
                                                   if np.isfinite(ends).all() else np.nan))
            rows.append(row)
            sensitivity.append(leave_one_node_out(frame, feature, first, second))
            order.append(order_check(frame, feature, first, second))
    results = pd.DataFrame(rows).assign(dataset=dataset)
    return dict(frame=frame, coverage=coverage(frame), results=results,
                workload=workload_check(frame, bootstraps, seed).assign(dataset=dataset),
                elasticity=elasticity.assign(dataset=dataset),
                sensitivity=pd.concat(sensitivity).assign(dataset=dataset),
                order=pd.concat(order).assign(dataset=dataset))


def save(output, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("coverage", "results", "workload", "elasticity", "sensitivity", "order"):
        table = output[name]
        table.to_csv(out_dir / f"{name}.csv", index=(name == "coverage"))


def holm_table(results):
    """Holm correction over the primary family: E vs N, two outcomes x two
    statistics x four datasets. MP comparisons are descriptive: they are read
    against the effect their extra length predicts, not tested."""
    long = []
    for row in results.loc[results.comparison.eq("E vs N")].to_dict("records"):
        for statistic in ("gap", "theta"):
            long.append(dict(dataset=row["dataset"], comparison=row["comparison"], outcome=row["outcome"],
                             statistic=statistic, p=row[f"p_{statistic}"]))
    long = pd.DataFrame(long)
    long["p_holm"] = multipletests(long.p, method="holm")[1]
    return long
