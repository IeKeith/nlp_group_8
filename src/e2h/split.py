"""Random, contest-stratified split of E2H-AMC (split_v2).

The data is used as released by Easy2Hard-Bench: no deduplication, no grouping of problems.

Layout (one file, data/splits/split_<version>.parquet, read by every notebook):
  test  (15%)      random problems, 15% of EACH contest; fixed and shared by every estimator,
                   scored only in 07_evaluate
  val   (15%)      random problems, 15% of each contest; early stopping, HP search, probe layer choice
  train (70%)      the rest
  CV protocol      the 85% dev part (train + val) is cut into 5 random contest-stratified folds
                   (`cv_fold` 0..4, -1 = test). Fold k: train on the other 4 dev folds, predict fold k.
  label efficiency in_train_{10,25,50,100}: nested subsets of the training set (10 within 25 within 50
                   within 100), each keeping the contest mix of the full training set

`group_id` is the contest paper (contest x year x month x round). It is not used to split; the
bootstrap in 07_evaluate resamples papers within contests, because problems on one paper are rated
from the same group of contestants.

Only numpy's seeded generator is used, so the split is identical on every machine and library version.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

TEST_FRAC = 0.15
VAL_FRAC = 0.15
N_DEV_FOLDS = 5
FRACTIONS = (0.10, 0.25, 0.50, 1.0)


def make_split(df: pd.DataFrame, seed: int = 20261116) -> tuple[pd.DataFrame, dict]:
    """70/15/15 random split stratified by contest, plus 5 CV folds and nested label-budget subsets."""
    rng = np.random.default_rng(seed)
    tags = df["tag"].astype(str).to_numpy()
    n = len(df)
    split = np.full(n, "train", dtype=object)
    cv_fold = np.full(n, -1, dtype=np.int64)     # explicit: the default int is int32 on Windows with numpy < 2
    for t in sorted(np.unique(tags)):
        idx = rng.permutation(np.flatnonzero(tags == t))
        n_test, n_val = int(round(TEST_FRAC * len(idx))), int(round(VAL_FRAC * len(idx)))
        split[idx[:n_test]] = "test"
        split[idx[n_test:n_test + n_val]] = "val"
        dev = rng.permutation(idx[n_test:])                 # train + val of this contest
        cv_fold[dev] = np.arange(len(dev)) % N_DEV_FOLDS   # equal-sized folds within each contest
    out = pd.DataFrame({
        "problem_id": df["problem_id"].to_numpy(),
        "group_id": pd.factorize(df["paper_id"])[0],
        "partition": np.where(split == "test", "test", "dev"),
        "cv_fold": cv_fold,
        "split": split,
    })
    out = _nested_subsets(out, tags, seed + 1)
    meta = {"seed": seed, "method": "random, stratified by contest", "test_frac": TEST_FRAC,
            "val_frac": VAL_FRAC, "n_dev_folds": N_DEV_FOLDS, "dedup": "none (data as released)",
            "sizes": out["split"].value_counts().to_dict()}
    return out, meta


def _nested_subsets(out: pd.DataFrame, tags: np.ndarray, seed: int) -> pd.DataFrame:
    """One fixed random order of the train items within each contest; the f-subset is the first
    round(f * n_contest) items. Prefixes of one order => 10% within 25% within 50% within 100%,
    and every subset keeps the contest mix of the full training set."""
    out = out.copy()
    rng = np.random.default_rng(seed)
    is_train = (out["split"] == "train").to_numpy()
    pos = np.full(len(out), np.inf)       # rank of the item inside its contest's random order / n_contest
    for t in sorted(np.unique(tags[is_train])):
        idx = np.flatnonzero(is_train & (tags == t))
        perm = rng.permutation(idx)
        pos[perm] = (np.arange(len(perm)) + 1) / len(perm)
    for f in FRACTIONS:
        out[f"in_train_{int(round(f * 100))}"] = is_train & (pos <= f + 1e-9)
    return out


def cv_train_ids(split: pd.DataFrame, fold: int) -> pd.Series:
    """CV protocol, fold k: train on the dev items outside fold k. Test items are never trained on."""
    return split.loc[(split["partition"] == "dev") & (split["cv_fold"] != fold), "problem_id"]


def describe_split(df: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    m = df.merge(split, on="problem_id")
    tab = pd.crosstab(m["tag"], m["split"], margins=True)
    return tab[["train", "val", "test", "All"]]


def save_split(split: pd.DataFrame, meta: dict, path) -> None:
    split.to_parquet(path, index=False)
    with open(str(path).replace(".parquet", ".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
