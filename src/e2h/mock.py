"""MOCK predictions for testing 07_evaluate / 08_cost_benefit on CPU before any GPU run exists.

Writes to runs_mock/ (never to runs/) and every meta.json carries "mock": true. The numbers are
synthetic: rating + contest-level noise + item noise, with an invented cost profile. They exist to
exercise the code paths (ties, unparseable outputs, CV folds, label fractions, HP-search trials),
NOT to anticipate results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_config
from .paths import ROOT
from .runs import RunWriter

MOCK_ROOT = ROOT / "runs_mock"

# (within-contest signal, gpu-hours one-off, s/problem, tokens out) per method -- invented
PROFILE = {
    "prompting": (0.25, 0.0, 0.60, 2),
    "probe": (0.45, 0.6, 0.15, 0),
    "finetune": (0.55, 6.0, 0.15, 0),
    "instruct": (0.50, 6.5, 0.45, 5),
}


def _pred(df, method, inp, rng, frac=1.0):
    sig, *_ = PROFILE[method]
    sig = sig * (1.15 if inp == "problem_solution" else 1.0) * (0.6 + 0.4 * frac)
    z = (df["rating"] - df.groupby("tag", observed=True)["rating"].transform("mean")) / df["rating"].std()
    contest = df.groupby("tag", observed=True)["rating"].transform("mean")
    p = contest + sig * z * df["rating"].std() + rng.normal(0, 0.06, len(df)) * (1 - sig)
    if method == "prompting":                 # integer 1-9 scale, lots of ties
        return np.clip(np.round(1 + 8 * p), 1, 9)
    return p.to_numpy()


def write_mock_runs(df: pd.DataFrame, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    dirs = []
    for method in PROFILE:
        for inp in ("problem", "problem_solution"):
            fracs = (0.10, 0.25, 0.50, 1.0) if (inp == "problem" and method != "prompting") else (1.0,)
            for frac in fracs:
                roles = [("final", None)]
                if frac == 1.0 and method != "prompting":
                    roles += [("cv", k) for k in range(5)]
                    if method in ("finetune", "instruct"):
                        roles += [("hp_search", lr) for lr in (5e-5, 1e-4, 2e-4)]
                for role, fold in roles:
                    o = {"input": inp, "train_fraction": frac, "run_role": role}
                    if role == "hp_search":
                        o["learning_rate"], fold = fold, None
                    cfg = load_config(method, o)
                    w = RunWriter(cfg, method, runs_root=MOCK_ROOT, fold=fold,
                                  tag=f"mock{rng.integers(1e6)}")
                    if role == "cv":
                        sub = df[df.cv_fold == fold].assign(eval_split="oof")
                    elif method == "prompting":     # like 02_prompting: every problem is rated
                        sub = df.assign(eval_split=df.split)
                    else:
                        sub = df[df.split.isin(["val", "test"])].assign(eval_split=lambda d: d.split)
                    pred = _pred(sub, method, inp, rng, frac)
                    out = pd.DataFrame({"problem_id": sub.problem_id.to_numpy(),
                                        "eval_split": sub.eval_split.to_numpy(), "pred": pred})
                    if method in ("prompting", "instruct"):
                        bad = rng.random(len(out)) < 0.02
                        out["parse_ok"] = ~bad
                        out.loc[bad, "pred"] = np.nan
                        out["raw_output"] = np.where(bad, "I think it is moderately hard", out["pred"].astype(str))
                        if method == "prompting":   # continuous expected rating, never missing
                            out["pred_expected"] = np.clip(pred + rng.normal(0, 0.3, len(pred)), 1, 9)
                        else:                       # instruct(E): digit-weighted rating in [0, 1]
                            out["pred_expected"] = np.clip(pred + rng.normal(0, 0.02, len(pred)), 0, 1)
                    _, gpuh, spp, tout = PROFILE[method]
                    tin = (120 if inp == "problem" else 330) + rng.integers(-5, 5)
                    n_test = int((out.eval_split == "test").sum())
                    cost = {"gpu_name": "MOCK", "n_gpus": 1, "gpu_hour_usd": 2.5, "inference_batch_size": 8,
                            "one_off_gpu_hours": gpuh * frac * (1.3 if inp != "problem" else 1),
                            "per_problem_gpu_hours_total": spp * max(n_test, 1) / 3600,
                            "infer_s_per_problem": spp * (1.5 if inp != "problem" else 1),
                            "tokens_in_per_problem": float(tin), "tokens_out_per_problem": float(tout),
                            "peak_mem_gb": 60.0, "trainable_params": 0 if method == "prompting" else
                            (5121 if method == "probe" else 64_000_000)}
                    cost["total_gpu_hours"] = cost["one_off_gpu_hours"] + cost["per_problem_gpu_hours_total"]
                    dirs.append(w.finalize(out, cost, extra_meta={"mock": True}))
    dirs.append(write_mock_agents_run(df, rng))
    return dirs


def write_mock_agents_run(df: pd.DataFrame, rng) -> object:
    """One synthetic 09_agents run (problem only, test only): binomial solves out of N with a pass
    probability that falls with the rating, so it shows the ceiling / floor ties of the real method."""
    from .agents import score_problems
    cfg = load_config("agents", {"input": "problem"})
    N, cap = int(cfg["n_agents"]), int(cfg["decoding"]["max_new_tokens"])
    w = RunWriter(cfg, "agents", runs_root=MOCK_ROOT, tag=f"mock{rng.integers(1e6)}")
    sub = df[df.split == "test"]
    p_solve = 1 / (1 + np.exp((sub["rating"].to_numpy() - 0.55) / 0.08 + rng.normal(0, 0.8, len(sub))))
    att = []
    for pid, p in zip(sub.problem_id, p_solve):
        for a in range(N):
            ok = rng.random() < p
            att.append({"problem_id": pid, "attempt": a, "correct": ok,
                        "norm_answer": "42" if ok else str(rng.integers(0, 4)),
                        "tokens_out": int(min(cap, rng.normal(400 + 500 * (1 - p), 120))),
                        "hit_max_tokens": False, "answer_source": "boxed"})
    att = pd.DataFrame(att)
    att["tokens_out"] = att.tokens_out.clip(lower=20)
    out = score_problems(att, N, cap).assign(eval_split="test", parse_ok=True)
    n = len(sub)
    tok_out = float(att.tokens_out.sum() / n)
    cost = {"gpu_name": "MOCK", "n_gpus": 1, "gpu_hour_usd": 2.5, "inference_batch_size": 8,
            "one_off_gpu_hours": 0.0, "per_problem_gpu_hours_total": 40.0 * n / 3600,
            "infer_s_per_problem": 40.0, "tokens_in_per_problem": 200.0 * N,
            "tokens_out_per_problem": tok_out, "peak_mem_gb": 60.0, "trainable_params": 0}
    cost["total_gpu_hours"] = cost["per_problem_gpu_hours_total"]
    return w.finalize(out, cost, extra_meta={"mock": True, "answer_key_used": True, "n_agents": N})
