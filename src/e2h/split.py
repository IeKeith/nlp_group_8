"""Leakage-aware split of E2H-AMC.

Unit of splitting = a *leakage group*: the connected component of
  (a) problems on the same paper (contest x year x month x round), and
  (b) near-duplicate problems on papers of the SAME YEAR (mostly AMC 10A/12A and 10B/12B twins).
      A pair is a near-duplicate if EITHER its char 3-5-gram TF-IDF cosine on the raw text is
      >= NEAR_DUP_THRESHOLD (0.75), OR its cosine on LaTeX-normalised text is >= SAME_ANSWER_THRESHOLD
      (0.60) AND the two answers are identical. The second rule catches twins whose only difference
      is markup ("$3$ cm" vs "$3$ with a text-mode cm"), which the raw rule misses; requiring the same answer keeps
      it from matching problems that merely share notation.
so twin problems and HMMT guts problems that quote each other's answers never straddle splits.
Cross-YEAR near-duplicates (~50 pairs, e.g. a 2005 problem re-used in 2011) are NOT merged, because
chaining them merges whole papers into components of up to ~400 items and wrecks stratification.
Instead they are listed in the dup-pairs file and the NON-test member is dropped from training
(`in_train_*` columns for the main protocol, `cv_train_ids()` for CV), so test stays intact.

Layout (one file, data/splits/split_<version>.parquet, read by every notebook):
  test (~15%)      fixed, shared by every estimator, touched only in 07_evaluate
  dev  (~85%)      split into 5 grouped, contest-stratified folds (cv_fold 0..4)
  main protocol    train = dev folds 1-4, val = dev fold 0  (val is for early stopping / HP / layer choice)
  CV protocol      for k in 0..4: train on the other 4 dev folds, predict fold k (out-of-fold)
  label efficiency in_train_{10,25,50,100}: nested item-level subsets of the main-protocol train set
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

NEAR_DUP_THRESHOLD = 0.75
SAME_ANSWER_THRESHOLD = 0.60
N_DEV_FOLDS = 5
TEST_FOLDS = 7          # test = 1 of 7 grouped folds = ~14-15%
FRACTIONS = (0.10, 0.25, 0.50, 1.0)


_CMD_KEEP = re.compile(r"\\(text|mathrm|textbf|mbox|operatorname|emph|textit)\s*")
_CMD_DROP = re.compile(r"\\(left|right|displaystyle|quad|qquad|[,;!])")


def normalize_latex(t: str) -> str:
    t = t.lower()
    t = _CMD_KEEP.sub(" ", t)
    t = _CMD_DROP.sub(" ", t)
    t = t.replace("dfrac", "frac").replace("tfrac", "frac")
    t = re.sub(r"[$\{\}\\~]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _cosine_pairs(texts, threshold):
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2).fit_transform(texts)
    S = (X @ X.T).tocoo()               # rows are L2-normalised, so this is cosine similarity
    m = (S.row < S.col) & (S.data >= threshold)
    return pd.DataFrame({"i": S.row[m], "j": S.col[m], "sim": S.data[m]})


def near_duplicate_pairs(texts: pd.Series, threshold: float = NEAR_DUP_THRESHOLD,
                         answers: pd.Series | None = None) -> pd.DataFrame:
    """Raw-text rule (cosine >= threshold); plus, if `answers` is given, the same-answer rule.
    Indices refer to positions in `texts` (pass a frame with a RangeIndex)."""
    raw = _cosine_pairs(texts.str.lower().str.replace(r"\s+", " ", regex=True), threshold)
    raw["rule"] = "raw"
    if answers is None:
        return raw
    norm = _cosine_pairs(texts.map(normalize_latex), SAME_ANSWER_THRESHOLD)
    ans = answers.map(normalize_latex).str.replace(" ", "").to_numpy()
    norm = norm[ans[norm["i"]] == ans[norm["j"]]].assign(rule="same_answer")
    both = pd.concat([raw, norm]).sort_values("sim", ascending=False).drop_duplicates(["i", "j"])
    return both.sort_values(["i", "j"]).reset_index(drop=True)


def same_year_pairs(df: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    y = df["year"].to_numpy()
    return pairs[y[pairs["i"]] == y[pairs["j"]]]


def leakage_groups(df: pd.DataFrame, pairs: pd.DataFrame) -> np.ndarray:
    """Pass only the pairs that should MERGE groups (same_year_pairs)."""
    n = len(df)
    paper_codes = pd.factorize(df["paper_id"])[0]
    # link each problem to the first problem of its paper
    first = pd.Series(np.arange(n)).groupby(paper_codes).transform("first").to_numpy()
    rows = np.concatenate([np.arange(n), pairs["i"].to_numpy()])
    cols = np.concatenate([first, pairs["j"].to_numpy()])
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, labels = connected_components(A, directed=False)
    return labels


def _balance_score(df, mask, target_frac):
    """How far a candidate test set is from the global contest mix and rating distribution."""
    sub, full = df[mask], df
    # per-contest share that lands in the candidate set (each contest should get ~target_frac of its
    # items, so small contests such as AIME are not left with one or two papers)
    share = sub["tag"].value_counts() / full["tag"].value_counts()
    contest_dev = (share.reindex(full["tag"].value_counts().index, fill_value=0) - target_frac).abs().max()
    q = np.linspace(0.1, 0.9, 9)
    rating_dev = np.abs(np.quantile(sub["rating"], q) - np.quantile(full["rating"], q)).max()
    size_dev = abs(mask.mean() - target_frac)
    return contest_dev + rating_dev + size_dev


def residual_pairs(df: pd.DataFrame, pairs: pd.DataFrame, groups: np.ndarray) -> pd.DataFrame:
    """Near-duplicate pairs whose members ended up in DIFFERENT leakage groups."""
    r = pairs[groups[pairs["i"]] != groups[pairs["j"]]]
    pid = df["problem_id"].to_numpy()
    return pd.DataFrame({"problem_id_a": pid[r["i"]], "problem_id_b": pid[r["j"]], "sim": r["sim"].to_numpy()})


def make_split(df: pd.DataFrame, groups: np.ndarray, seed: int = 20261116, n_candidates: int = 200,
               test_frac: float = 0.15, dup_pairs: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Choose the test fold among `n_candidates` random grouped-stratified partitions by how well it
    matches each contest's 15% share, the rating deciles and the target size (labels only, never any
    model output). Then 5 grouped stratified folds on the rest, chosen the same way, and nested
    label-budget subsets."""
    y_strat = df["tag"].astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_candidates):
        rs = int(rng.integers(0, 2**31 - 1))
        sgkf = StratifiedGroupKFold(n_splits=TEST_FOLDS, shuffle=True, random_state=rs)
        for _, te in sgkf.split(df, y_strat, groups):
            mask = np.zeros(len(df), bool); mask[te] = True
            s = _balance_score(df, mask, test_frac)
            if best is None or s < best[0]:
                best = (s, mask, rs)
    score, test_mask, test_rs = best

    out = pd.DataFrame({"problem_id": df["problem_id"].to_numpy(), "group_id": groups})
    out["partition"] = np.where(test_mask, "test", "dev")
    out["cv_fold"] = -1
    dev_idx = np.flatnonzero(~test_mask)
    dev_df = df.iloc[dev_idx]
    # Dev folds: among n_candidates grouped stratified 5-fold partitions, keep the one whose
    # best-balanced fold (-> val) is closest to the dev distribution, with a smaller weight on the
    # worst fold so CV folds stay usable. Again labels only, no model output.
    best_dev = None
    for _ in range(n_candidates):
        rs = int(rng.integers(0, 2**31 - 1))
        folds = np.full(len(dev_idx), -1)
        sgkf = StratifiedGroupKFold(n_splits=N_DEV_FOLDS, shuffle=True, random_state=rs)
        for k, (_, va) in enumerate(sgkf.split(dev_idx, y_strat[dev_idx], groups[dev_idx])):
            folds[va] = k
        sc = [_balance_score(dev_df, folds == k, 1 / N_DEV_FOLDS) for k in range(N_DEV_FOLDS)]
        total = min(sc) + 0.5 * max(sc)
        if best_dev is None or total < best_dev[0]:
            best_dev = (total, folds, int(np.argmin(sc)), rs, min(sc))
    _, folds, best_k, dev_rs, val_score = best_dev
    swap = {best_k: 0, 0: best_k}             # the best-balanced fold becomes fold 0 = validation
    out.loc[dev_idx, "cv_fold"] = [swap.get(k, k) for k in folds]
    out["split"] = np.select([out.partition == "test", out.cv_fold == 0], ["test", "val"], "train")

    # nested label-efficiency subsets (ITEM level: leakage cannot occur inside the training set, and
    # item sampling hits the budget exactly; group sampling overshot 10% -> 19.5%)
    out = _nested_subsets(out, df["tag"].astype(str).to_numpy(), seed + 1)
    out = _drop_residual_dups_main(out, dup_pairs) if dup_pairs is not None else out

    meta = {"seed": seed, "n_candidates": n_candidates, "test_random_state": test_rs,
            "test_balance_score": float(score), "dev_random_state": dev_rs, "val_balance_score": float(val_score),
            "same_answer_threshold": SAME_ANSWER_THRESHOLD,
            "near_dup_threshold": NEAR_DUP_THRESHOLD, "n_groups": int(len(np.unique(groups))),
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
    for t in np.unique(tags[is_train]):
        idx = np.flatnonzero(is_train & (tags == t))
        perm = rng.permutation(idx)
        pos[perm] = (np.arange(len(perm)) + 1) / len(perm)
    for f in FRACTIONS:
        out[f"in_train_{int(round(f * 100))}"] = is_train & (pos <= f + 1e-9)
    return out


def _drop_residual_dups_main(out: pd.DataFrame, dup_pairs: pd.DataFrame) -> pd.DataFrame:
    """Main protocol: a train item that is a near-duplicate of a val or test item is not trained on."""
    out = out.copy()
    split_of = dict(zip(out["problem_id"], out["split"]))
    drop = set()
    for a, b in zip(dup_pairs["problem_id_a"], dup_pairs["problem_id_b"]):
        sa, sb = split_of[a], split_of[b]
        if sa == "train" and sb != "train":
            drop.add(a)
        elif sb == "train" and sa != "train":
            drop.add(b)
    out["near_dup_of_eval"] = out["problem_id"].isin(drop)
    for c in [c for c in out.columns if c.startswith("in_train_")]:
        out[c] = out[c] & ~out["near_dup_of_eval"]
    return out


def cv_train_ids(split: pd.DataFrame, fold: int, dup_pairs: pd.DataFrame) -> pd.Series:
    """CV protocol, fold k: train on dev items outside fold k, minus near-duplicates of fold-k or
    test items. (Test items are never trained on in any protocol.)"""
    held = set(split.loc[(split["cv_fold"] == fold) | (split["partition"] == "test"), "problem_id"])
    cand = split.loc[(split["partition"] == "dev") & (split["cv_fold"] != fold), "problem_id"]
    bad = set()
    for a, b in zip(dup_pairs["problem_id_a"], dup_pairs["problem_id_b"]):
        if a in held and b not in held:
            bad.add(b)
        elif b in held and a not in held:
            bad.add(a)
    return cand[~cand.isin(bad)]


def describe_split(df: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    m = df.merge(split, on="problem_id")
    tab = pd.crosstab(m["tag"], m["split"], margins=True)
    return tab[["train", "val", "test", "All"]]


def save_split(split: pd.DataFrame, meta: dict, path, dup_pairs: pd.DataFrame | None = None) -> None:
    split.to_parquet(path, index=False)
    if dup_pairs is not None:
        dup_pairs.to_parquet(str(path).replace(".parquet", "_dup_pairs.parquet"), index=False)
    with open(str(path).replace(".parquet", ".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
