"""Metrics, bootstrap and paired tests used by 07_evaluate.

Every metric is a function  f(y, p, ctx) -> float  where y = gold ratings, p = predictions and ctx is
a dict of aligned arrays ("contest", "length", ...). Any new metric with that signature can be
added to METRICS and gets CIs and paired tests for free.

Definitions
-----------
spearman      CO-PRIMARY ("overall rho"). Pearson correlation of the ranks of y and p over all n
              test items; ties get their AVERAGE rank (scipy.stats.spearmanr). Range [-1, 1].
pearson       Pearson correlation of raw y and p. Range [-1, 1]. Unitless.
within_rho    CO-PRIMARY ("within-contest rho"). For each contest c (AMC8, AMC10, AMC12, AIME,
              HMMT-Nov, HMMT-Feb) with n_c >= MIN_N_CONTEST test items, rho_c = Spearman rho of y and
              p over the items of c only (average-rank ties). Combined as the n_c-WEIGHTED mean
              sum_c n_c rho_c / sum_c n_c, where n_c = number of test problems in contest c (contests
              with n_c < MIN_N_CONTEST are left out of both sums). A prediction that is constant
              inside a contest gets rho_c = 0 by definition. Why co-primary: contest identity alone
              (the contest-mean reference) gives overall rho = 0.96 but within-contest rho = 0, so
              overall rho mostly measures whether an estimator recognises the contest.
within_rho_unweighted  Same rho_c, combined as the plain mean over contests (each contest counts
              equally). Reported next to within_rho as a check; within_rho is the headline.
partial_len   Partial Spearman of y and p controlling for problem length: rank-transform y, p and
              length, regress the y-ranks and p-ranks on the length-ranks (OLS with intercept),
              correlate the two residual vectors.
partial_len_contest  As partial_len but the regression also includes contest dummies.
partial_pslen_contest  As partial_len_contest but with problem + solution length (chars), the
              control that matters for P+S estimators (solution length alone: within rho ~0.5).

Bootstrap
---------
Resampling unit: items are resampled in CLUSTERS (leakage groups ~ papers) WITHIN contest strata.
Items on one paper share a calibration and a style, so they are not independent; resampling single
items would give CIs that are too narrow. Strata keep the contest mix fixed, matching how the test
set was built. B resamples are drawn ONCE with a fixed seed and reused for every condition and
metric, so differences between conditions are PAIRED.
CI: percentile (default) and BCa (bias-corrected and accelerated; acceleration from a
leave-one-cluster-out jackknife). Percentile is the headline because it is transparent; BCa is
reported as a check, since rho is bounded and its sampling distribution is skewed near 1.
Paired test: delta*_b = m(A)_b - m(B)_b. 95% CI = percentiles of delta*. Two-sided p =
min(1, 2 * min(P*(delta* <= 0), P*(delta* >= 0))) (bootstrap CI inversion, resolution 1/B).
Multiple comparisons: Holm-Bonferroni. The two co-primary metrics form ONE family (every planned
contrast x {spearman, within_rho}), so claiming a difference on either metric is corrected for having
looked at both. Secondary metrics are corrected within each metric and are descriptive.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

MIN_N_CONTEST = 10


# ----------------------------------------------------------------------------- point metrics
def _rank(x):
    return stats.rankdata(x, method="average")


def _corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def spearman(y, p, ctx=None):
    return _corr(_rank(y), _rank(p))


def pearson(y, p, ctx=None):
    return _corr(np.asarray(y, float), np.asarray(p, float))


def per_contest_rho(y, p, contest):
    out = {}
    for c in pd.unique(contest):
        m = contest == c
        if m.sum() >= MIN_N_CONTEST:
            # a prediction that is constant inside the contest carries no ordering information:
            # rho_c is defined as 0 (otherwise it is undefined and the contest would silently drop out)
            rho = 0.0 if np.ptp(p[m]) == 0 else spearman(y[m], p[m])
            out[c] = (rho, int(m.sum()))
    return out


def within_rho(y, p, ctx):
    d = per_contest_rho(y, p, ctx["contest"])
    vals = [(r, n) for r, n in d.values() if np.isfinite(r)]
    if not vals:
        return np.nan
    r, n = np.array(vals).T
    return float((r * n).sum() / n.sum())


def within_rho_unweighted(y, p, ctx):
    d = per_contest_rho(y, p, ctx["contest"])
    vals = [r for r, _ in d.values() if np.isfinite(r)]
    return float(np.mean(vals)) if vals else np.nan


def _residualize(v, X):
    beta, *_ = np.linalg.lstsq(X, v, rcond=None)
    return v - X @ beta


def _partial(y, p, X):
    return _corr(_residualize(_rank(y), X), _residualize(_rank(p), X))


def partial_len(y, p, ctx):
    X = np.column_stack([np.ones(len(y)), _rank(ctx["length"])])
    return _partial(y, p, X)


def partial_len_contest(y, p, ctx):
    dummies = pd.get_dummies(pd.Series(ctx["contest"]), drop_first=False).to_numpy(float)
    X = np.column_stack([dummies, _rank(ctx["length"])])     # dummies span the intercept
    return _partial(y, p, X)


def partial_pslen_contest(y, p, ctx):
    """Partial rho controlling for contest and problem + solution length (chars). Solution length
    alone reaches within-contest rho ~0.5 on E2H-AMC, so this is the fair check for P+S estimators."""
    dummies = pd.get_dummies(pd.Series(ctx["contest"]), drop_first=False).to_numpy(float)
    X = np.column_stack([dummies, _rank(ctx["length_ps"])])
    return _partial(y, p, X)


PRIMARY_METRICS = ("spearman", "within_rho")   # co-primary; Holm runs over BOTH jointly

METRICS = {
    "spearman": spearman,
    "pearson": pearson,
    "within_rho": within_rho,
    "within_rho_unweighted": within_rho_unweighted,
    "partial_len": partial_len,
    "partial_len_contest": partial_len_contest,
    "partial_pslen_contest": partial_pslen_contest,
}


# ----------------------------------------------------------------------------- bootstrap
@dataclass
class BootstrapPlan:
    """Index sets shared by every condition (=> paired)."""
    idx: list            # list of B integer arrays into the evaluation item order
    clusters: np.ndarray
    strata: np.ndarray
    B: int
    seed: int


def make_bootstrap_plan(clusters, strata, B: int = 10_000, seed: int = 0) -> BootstrapPlan:
    clusters = np.asarray(clusters); strata = np.asarray(strata)
    rng = np.random.default_rng(seed)
    by_stratum = []
    for s in pd.unique(strata):
        cl = pd.unique(clusters[strata == s])
        members = [np.flatnonzero((clusters == c) & (strata == s)) for c in cl]
        by_stratum.append(members)
    idx = []
    for _ in range(B):
        parts = []
        for members in by_stratum:
            pick = rng.integers(0, len(members), len(members))
            parts.extend(members[i] for i in pick)
        idx.append(np.concatenate(parts))
    return BootstrapPlan(idx, clusters, strata, B, seed)


def _subset_ctx(ctx, ix):
    return {k: np.asarray(v)[ix] for k, v in ctx.items()}


def bootstrap_dist(metric, y, p, ctx, plan: BootstrapPlan) -> np.ndarray:
    y = np.asarray(y, float); p = np.asarray(p, float)
    return np.array([metric(y[ix], p[ix], _subset_ctx(ctx, ix)) for ix in plan.idx])


def jackknife_clusters(metric, y, p, ctx, clusters) -> np.ndarray:
    y = np.asarray(y, float); p = np.asarray(p, float)
    out = []
    for c in pd.unique(clusters):
        keep = np.flatnonzero(clusters != c)
        out.append(metric(y[keep], p[keep], _subset_ctx(ctx, keep)))
    return np.array(out)


def percentile_ci(dist, alpha=0.05):
    d = dist[np.isfinite(dist)]
    if len(d) == 0:
        return np.nan, np.nan
    return float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))


def bca_ci(theta_hat, dist, jack, alpha=0.05):
    d = dist[np.isfinite(dist)]
    jack = jack[np.isfinite(jack)]
    if len(d) == 0 or len(jack) < 2 or not np.isfinite(theta_hat):
        return np.nan, np.nan
    prop = np.clip((d < theta_hat).mean() + 0.5 * (d == theta_hat).mean(), 1e-6, 1 - 1e-6)
    z0 = stats.norm.ppf(prop)
    jm = jack.mean()
    num = ((jm - jack) ** 3).sum()
    den = 6.0 * (((jm - jack) ** 2).sum()) ** 1.5
    a = num / den if den > 0 else 0.0
    zs = stats.norm.ppf([alpha / 2, 1 - alpha / 2])
    adj = stats.norm.cdf(z0 + (z0 + zs) / (1 - a * (z0 + zs)))
    return float(np.quantile(d, adj[0])), float(np.quantile(d, adj[1]))


def paired_test(dist_a, dist_b, alpha=0.05):
    delta = dist_a - dist_b
    delta = delta[np.isfinite(delta)]
    if len(delta) == 0:
        return {"delta_mean": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p_boot": np.nan}
    lo, hi = np.quantile(delta, [alpha / 2, 1 - alpha / 2])
    p = min(1.0, 2 * min((delta <= 0).mean(), (delta >= 0).mean()))
    return {"delta_mean": float(delta.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "p_boot": float(p)}


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
