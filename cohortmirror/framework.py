"""The three CohortMirror readouts, paired intervals and matched evaluation size.

Input is one row per fitted model and tested participant, with the columns in
COLUMNS. A row belongs to the source evaluation when ``test_cohort`` equals
``source_cohort`` and to the external evaluation otherwise. Scores and
thresholds are used exactly as supplied: nothing is refitted or recalibrated.
"""
import numpy as np
import pandas as pd

COLUMNS = ["source_cohort", "test_cohort", "candidate", "condition", "fold",
           "participant", "label", "score", "threshold"]
MODEL = ["source_cohort", "candidate", "condition", "fold"]


def read_scores(path):
    """Read a score table, keep participant keys as text and validate it."""
    return validate(pd.read_csv(path, dtype={"participant": str}))


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(scores):
    """Check that the design is paired, reciprocal and complete."""
    missing = [c for c in COLUMNS if c not in scores.columns]
    _require(not missing, f"Missing columns: {missing}")
    s = scores[COLUMNS].copy()
    _require(not s.isna().any().any(), "Empty values are not allowed")
    _require(s.label.isin([0, 1]).all(), "label must be 0 (control) or 1 (case)")
    _require(np.isfinite(s[["score", "threshold"]].to_numpy(float)).all(), "Scores must be finite")
    cohorts = sorted(s.source_cohort.unique())
    _require(len(cohorts) == 2 and set(s.test_cohort) == set(cohorts),
             "Exactly two cohorts are needed, each used as source and as external target")
    _require(s.condition.nunique() == 2, "Exactly two training conditions are needed")
    _require(not s.duplicated(MODEL + ["test_cohort", "participant"]).any(),
             "A participant is scored twice by one model")
    _require(s.groupby(MODEL).threshold.nunique().eq(1).all(),
             "A model must keep one threshold in both cohorts")
    _require(s.groupby(["test_cohort", "participant"]).label.nunique().eq(1).all(),
             "A participant has conflicting diagnoses")
    for cohort in cohorts:
        inner = s[(s.source_cohort == cohort) & (s.test_cohort == cohort)]
        outer = s[(s.source_cohort != cohort) & (s.test_cohort == cohort)]
        _require(len(inner) and len(outer), "Each cohort needs source and external scores")
        _require(inner.groupby("participant").fold.nunique().eq(1).all(),
                 "A source participant must be tested in one fold")
        everyone = set(inner.participant)
        for (candidate, condition), g in inner.groupby(["candidate", "condition"]):
            _require(set(g.participant) == everyone, f"Incomplete source scores: {candidate}, {condition}")
        _require(all(set(g.participant) == everyone for _, g in outer.groupby(MODEL)),
                 "Every model must score every external participant")
        _require(inner.groupby("fold").label.nunique().eq(2).all(),
                 "Every source fold needs cases and controls")
    candidates = set(s.candidate)
    for cohort in cohorts:
        g = s[s.source_cohort == cohort]
        expected = len(candidates) * 2 * g.fold.nunique()
        for part in (g[g.test_cohort == cohort], g[g.test_cohort != cohort]):
            _require(len(part[MODEL].drop_duplicates()) == expected,
                     "Every candidate needs both conditions, in every fold and both cohorts")
    return s


def _credits(cases, controls):
    """Pairwise AUC credits: 1 if the case scores higher, 0.5 for a tie."""
    d = np.asarray(cases)[:, None] - np.asarray(controls)[None, :]
    return (d > 0) + 0.5 * (d == 0)


def _auc(g):
    return _credits(g.score[g.label == 1], g.score[g.label == 0]).mean()


def fold_auc(scores):
    """AUC of every model in its source fold and in the whole external cohort."""
    return (scores.groupby(MODEL + ["test_cohort"])[["label", "score"]]
            .apply(_auc).rename("auc").reset_index())


def _mean_auc(scores):
    a = fold_auc(scores)
    a["setting"] = np.where(a.source_cohort == a.test_cohort, "source", "external")
    return a.groupby(["source_cohort", "setting", "candidate", "condition"]).auc.mean()


def _conditions(scores, baseline):
    values = sorted(scores.condition.unique())
    baseline = values[0] if baseline is None else baseline
    _require(baseline in values, f"Unknown baseline condition: {baseline}")
    return baseline, next(v for v in values if v != baseline)


def training_effects(scores, baseline=None):
    """Readout 1. Signed AUC contrast at source and externally, and their gap."""
    base, other = _conditions(scores, baseline)
    m = _mean_auc(scores).unstack("condition")
    d = (m[other] - m[base]).unstack("setting")
    d["gap"] = d["source"] - d["external"]
    d.columns.name = None
    return d.rename(columns={"source": "delta_source", "external": "delta_external"})[
        ["delta_source", "delta_external", "gap"]].reset_index()


def model_selection(scores):
    """Readout 2. Standing of the source leader among all external candidates.

    Equal AUCs are resolved by the sorted order of the candidate names.
    """
    rows = []
    for (cohort, condition), m in _mean_auc(scores).unstack("setting").groupby(
            level=["source_cohort", "condition"]):
        m = m.droplevel(["source_cohort", "condition"])
        leader, best = m.source.idxmax(), m.external.idxmax()
        rows.append(dict(
            source_cohort=cohort, condition=condition, source_leader=leader,
            source_auc=m.source[leader], external_auc=m.external[leader],
            external_rank=int((m.external > m.external[leader]).sum()) + 1,
            external_leader=best, highest_external_auc=m.external[best],
            shortfall=m.external[best] - m.external[leader]))
    return pd.DataFrame(rows)


def label_transitions(scores):
    """Readout 3. Labels assigned at the unchanged threshold, source to external."""
    s = scores.assign(
        positive=scores.score >= scores.threshold,
        setting=np.where(scores.source_cohort == scores.test_cohort, "source", "external"))
    single = (s.groupby(MODEL + ["setting"]).positive.nunique() == 1).unstack("setting")
    name = {True: "one", False: "both"}
    out = single.reset_index()
    out["transition"] = [f"{name[a]} to {name[b]}" for a, b in zip(out.source, out.external)]
    return out.drop(columns=["source", "external"]).rename_axis(columns=None)


def _cohort_arrays(scores, cohort, base, other):
    """Paired credit-difference matrices for everyone tested in one cohort."""
    s = scores[scores.test_cohort == cohort]
    inner = s[s.source_cohort == cohort]
    people = inner.drop_duplicates("participant").sort_values("participant").set_index("participant")
    label, fold = people.label.to_numpy(), people.fold.to_numpy()
    candidates = sorted(s.candidate.unique())
    external_folds = sorted(s.loc[s.source_cohort != cohort, "fold"].unique())

    def column(frame, candidate, condition):
        g = frame[(frame.candidate == candidate) & (frame.condition == condition)]
        return g.set_index("participant").score.loc[people.index].to_numpy()

    case, control = label == 1, label == 0
    same_fold = fold[case][:, None] == fold[control][None, :]
    pairs = {f: int(((fold == f) & case).sum() * ((fold == f) & control).sum()) for f in np.unique(fold)}
    weight = same_fold / np.vectorize(pairs.get)(fold[case])[:, None] / len(pairs)
    source, external = [], []
    for a in candidates:
        v = [column(inner, a, c) for c in (other, base)]
        source.append((_credits(v[0][case], v[0][control]) - _credits(v[1][case], v[1][control])) * weight)
        folds = []
        for f in external_folds:
            g = s[(s.source_cohort != cohort) & (s.fold == f)]
            v = [column(g, a, c) for c in (other, base)]
            folds.append(_credits(v[0][case], v[0][control]) - _credits(v[1][case], v[1][control]))
        external.append(np.stack(folds))
    return dict(label=label, fold=fold, candidates=candidates, external_folds=external_folds,
                source=np.stack(source), external=np.stack(external))


def paired_intervals(scores, baseline=None, draws=3000, seed=0):
    """Percentile 95% intervals from a paired participant bootstrap.

    Participants are resampled within cohort, fold and diagnosis and keep all
    their scores, so comparisons that share people stay dependent. Intervals
    are conditional on the fitted models and partitions.
    """
    base, other = _conditions(scores, baseline)
    cohorts = sorted(scores.source_cohort.unique())
    sampled = {}
    for i, cohort in enumerate(cohorts):
        c = _cohort_arrays(scores, cohort, base, other)
        rng = np.random.default_rng(seed + i)
        n = len(c["label"])
        strata = [np.flatnonzero((c["fold"] == f) & (c["label"] == y))
                  for f in np.unique(c["fold"]) for y in (0, 1)]
        count = np.zeros((draws, n))
        for b in range(draws):
            for s in strata:
                np.add.at(count[b], rng.choice(s, size=len(s), replace=True), 1)
        k, l = count[:, c["label"] == 1], count[:, c["label"] == 0]
        outer = c["external"].mean(axis=1) / (c["label"].sum() * (c["label"] == 0).sum())
        source_of_external = next(x for x in cohorts if x != cohort)
        for j, a in enumerate(c["candidates"]):
            sampled[cohort, "delta_source", a] = ((k @ c["source"][j]) * l).sum(axis=1)
            sampled[source_of_external, "delta_external", a] = ((k @ outer[j]) * l).sum(axis=1)
    point = training_effects(scores, baseline).set_index(["source_cohort", "candidate"])
    rows = []
    for cohort, a in point.index:
        d = {q: sampled[cohort, q, a] for q in ("delta_source", "delta_external")}
        d["gap"] = d["delta_source"] - d["delta_external"]
        for quantity, values in d.items():
            low, high = np.quantile(values, [0.025, 0.975])
            rows.append([cohort, a, quantity, point.loc[(cohort, a), quantity], low, high])
    return pd.DataFrame(rows, columns=["source_cohort", "candidate", "quantity", "estimate",
                                       "ci95_low", "ci95_high"])


def _allocate(rng, available, sizes, draws, reuse):
    """Choose external participants of one diagnosis for every source fold."""
    if reuse == "independent":
        return [np.argsort(rng.random((draws, available)), axis=1)[:, :k] for k in sizes]
    people = np.argsort(rng.random((draws, available)), axis=1)
    order = np.argsort(rng.random((draws, len(sizes))), axis=1)
    lengths = np.array(sizes)[order]
    starts = np.cumsum(lengths, axis=1) - lengths
    starts = np.take_along_axis(starts, np.argsort(order, axis=1), axis=1)
    return [np.take_along_axis(people, (starts[:, i, None] + np.arange(k)) % available, axis=1)
            for i, k in enumerate(sizes)]


def matched_size(scores, baseline=None, draws=20000, seed=0, reuse="minimum"):
    """Redraw every external evaluation at the case and control counts at source.

    Returns a one-row summary of the median absolute contrast before and after
    matching, and the signed matched contrast of each candidate. Ranges describe
    variation among subsets of the observed cohorts.
    """
    _require(reuse in ("minimum", "independent"), "reuse must be 'minimum' or 'independent'")
    base, other = _conditions(scores, baseline)
    cohorts = sorted(scores.source_cohort.unique())
    data = {c: _cohort_arrays(scores, c, base, other) for c in cohorts}
    matched, keys = [], []
    for i, cohort in enumerate(cohorts):
        source, target = data[cohort], data[next(x for x in cohorts if x != cohort)]
        rng = np.random.default_rng(seed + i)
        sizes = [[int(((source["fold"] == f) & (source["label"] == y)).sum())
                  for f in target["external_folds"]] for y in (1, 0)]
        available = [int((target["label"] == y).sum()) for y in (1, 0)]
        _require(all(max(k) <= n for k, n in zip(sizes, available)),
                 "An external cohort is smaller than a source fold")
        case = _allocate(rng, available[0], sizes[0], draws, reuse)
        control = _allocate(rng, available[1], sizes[1], draws, reuse)
        for j, a in enumerate(target["candidates"]):
            folds = [target["external"][j, f][case[f][:, :, None], control[f][:, None, :]].mean(axis=(1, 2))
                     for f in range(len(case))]
            matched.append(np.mean(folds, axis=0))
            keys.append((cohort, a))
    matched = np.stack(matched, axis=1)
    point = training_effects(scores, baseline).set_index(["source_cohort", "candidate"]).loc[keys]
    at_source = point.delta_source.abs().median()
    external = np.median(np.abs(matched), axis=1)
    low, middle, high = np.quantile(external, [0.025, 0.5, 0.975])
    r_low, r_middle, r_high = np.quantile(at_source - external, [0.025, 0.5, 0.975])
    summary = pd.DataFrame([dict(
        median_source=at_source, median_external_full=point.delta_external.abs().median(),
        median_external_matched=middle, matched_low=low, matched_high=high,
        attenuation_full=at_source - point.delta_external.abs().median(),
        attenuation_matched=r_middle, attenuation_low=r_low, attenuation_high=r_high)])
    detail = pd.DataFrame(keys, columns=["source_cohort", "candidate"]).assign(
        delta_external_full=point.delta_external.to_numpy(),
        delta_external_matched_mean=matched.mean(axis=0))
    return summary, detail
