"""Run selection and assembly for 08_evaluate / 09_cost_benefit. Reads run folders only."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .data import file_sha256
from .parsing import apply_unparseable_policy
from .paths import ROOT
from .runs import list_runs

GENERATIVE = {"prompting", "instruct"}
METHOD_ORDER = ["prompting", "probe", "finetune", "instruct"]


def condition_label(method: str, input_: str, train_fraction: float = 1.0, reference: str | None = None,
                    variant: str | None = None, strategy: str | None = None,
                    main_strategy: str | None = None) -> str:
    if isinstance(reference, str) and reference:   # NaN (missing reference) is truthy, so test the type
        return f"ref:{reference}"
    # prompting: only the main strategy (evaluation.prompting_main_strategy) is plain prompting/...;
    # every other strategy gets its name in brackets, e.g. prompting[cot_zero]/P or prompting(E)[cot_zero]/P
    tag = f"[{strategy}]" if (method == "prompting" and isinstance(main_strategy, str) and main_strategy
                                and isinstance(strategy, str) and strategy and strategy != main_strategy) else ""
    lab = f"{variant or method}{tag}/{'P' if input_ == 'problem' else 'P+S'}"
    if train_fraction and float(train_fraction) < 1.0:
        lab += f"@{int(round(float(train_fraction) * 100))}%"
    return lab


def select_runs(runs_dir, split_file, roles=("final",), primary_seed: int | None = None,
                include_mock: bool = False, main_strategy: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Complete runs of the given roles made with the CURRENT split file.
    Returns (selected, excluded-with-reason). With several runs for the same condition, fraction,
    fold and seed, the most recent is kept (older ones are listed as superseded)."""
    runs = list_runs(runs_dir)
    if runs.empty:
        return runs, runs
    sha = file_sha256(ROOT / split_file)
    runs["reference"] = runs.get("reference", pd.Series([None] * len(runs))).where(lambda s: s.notna(), None)
    if main_strategy is None:      # which prompting strategy is plain prompting/... (see condition_label)
        from .config import load_eval_config
        main_strategy = load_eval_config().get("prompting_main_strategy")
    strat = runs["strategy"] if "strategy" in runs else pd.Series([None] * len(runs), index=runs.index)
    runs["label"] = [condition_label(m, i, f, r, strategy=s, main_strategy=main_strategy) for m, i, f, r, s in
                     zip(runs.method, runs.input, runs.train_fraction, runs.reference, strat)]
    reason = pd.Series("", index=runs.index)
    reason[~runs.role.isin(roles)] = "role " + runs.role
    reason[(runs.split_sha256 != sha) & (reason == "")] = "different split file"
    if "mock" in runs and not include_mock:
        reason[(runs["mock"] == True) & (reason == "")] = "mock run"  # noqa: E712
    ok = runs[reason == ""].copy()
    ok["fold_key"] = ok["fold"].fillna(-1).astype(int)
    # HP-search trials share a label but differ in config: each trial is its own run (all are charged)
    ok["trial_key"] = np.where(ok["role"] == "hp_search", ok["config_hash"], "")
    ok = ok.sort_values("created")
    dup = ok.duplicated(["label", "fold_key", "seed", "trial_key"], keep="last")
    reason[ok.index[dup]] = "superseded by a newer run"
    ok = ok[~dup]
    if primary_seed is not None:
        multi = ok.groupby(["label", "fold_key"]).seed.transform("nunique") > 1
        drop = multi & (ok.seed != primary_seed)
        reason[ok.index[drop]] = "non-primary seed (used only in the seed-variance table)"
        ok = ok[~drop]
    excluded = runs.loc[reason != "", ["run_id", "label", "role", "seed"]].assign(reason=reason[reason != ""])
    return ok, excluded


def load_eval_frame(run_row, eval_splits, gold: pd.DataFrame, policy: str, pred_col: str = "pred") -> pd.DataFrame:
    p = pd.read_parquet(Path(run_row["dir"]) / "predictions.parquet")
    if eval_splits is not None:
        p = p[p.eval_split.isin(eval_splits)]
    if pred_col != "pred":
        if pred_col not in p.columns:
            return None                      # this run did not record the variant
        p = p.assign(pred=p[pred_col], parse_ok=np.isfinite(p[pred_col]))
    if run_row["method"] in GENERATIVE and "parse_ok" in p:
        p = apply_unparseable_policy(p, policy)
    return p.merge(gold, on="problem_id", how="left", validate="one_to_one")
