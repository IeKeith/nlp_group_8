"""Parsing generated ratings, and the policy for outputs that cannot be parsed.

Generation notebooks save the RAW text plus the parsed value and a flag. The unparseable policy is
applied only at evaluation time (08_evaluate), so it can be changed without regenerating.

Rules (documented in 08_evaluate):
1. Remove any <think>...</think> block (thinking is disabled by default, this is a safeguard).
2. Take the FIRST number in the remaining text (integer or decimal, optional leading sign).
3. The number must lie inside the allowed range ([scale_min, scale_max] for prompting,
   [0, 1] for instruction tuning); otherwise the output is unparseable (reason='out_of_range').
4. No number at all -> unparseable (reason='no_number').
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

_THINK = re.compile(r"<think>.*?</think>", re.S)
_NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)")


def parse_rating(text: str, lo: float, hi: float) -> tuple[float, bool, str]:
    if text is None:
        return np.nan, False, "empty"
    t = _THINK.sub("", text).strip()
    m = _NUM.search(t)
    if not m:
        return np.nan, False, "no_number"
    v = float(m.group())
    if not (lo <= v <= hi):
        return v, False, "out_of_range"
    return v, True, "ok"


def apply_unparseable_policy(df: pd.DataFrame, policy: str, pred_col: str = "pred",
                             ok_col: str = "parse_ok", by: str = "eval_split") -> pd.DataFrame:
    """Returns a copy where unparseable predictions are imputed or dropped.

    median: replace by the median of the run's parsed predictions on the same eval split. A constant
            prediction is tied with everything else that gets it and sits in the middle of the
            ranking, so it neither helps nor hurts the correlation systematically, and n stays
            fixed, which paired bootstrap tests need (every condition scored on the same items).
    drop:   remove the items (sensitivity analysis only; paired tests then use the intersection).
    """
    if ok_col not in df.columns:
        return df.copy()
    out = df.copy()
    bad = ~out[ok_col].astype(bool)
    if policy == "drop":
        return out[~bad].copy()
    if policy == "median":
        med = out[~bad].groupby(by)[pred_col].median()
        out[pred_col] = out[pred_col].astype(float)
        if bad.any():                     # pandas 3 rejects setting an empty str-typed selection
            out.loc[bad, pred_col] = out.loc[bad, by].map(med).astype(float).to_numpy()
        out["imputed"] = bad
        return out
    raise ValueError(policy)
