"""Student agents: the `agents` estimator (notebook 07a_agents).

1. N student agents (the study backbone, sampled, thinking off) solve each problem on their own. They
   see the PROBLEM ONLY. A student that runs out of tokens is told "time is up" and must give an answer.
2. Every final answer is compared with the dataset's `answer`: rules first (exact / numeric match, CPU),
   then the same backbone as a YES/NO judge, only for the pairs the rules cannot settle.
3. The CALIBRATION problems (the val split) turn "k of N students were right" into a difficulty on the
   rating scale. The thresholds are fitted there and then applied, unchanged, to the test problems.

Predictions per problem:
    pred            threshold for k, adjusted for how much the students wrote (primary)
    pred_threshold  threshold for k only

The answer key is used by the judge, the ratings of the calibration problems by the thresholds. The
contest and the solution never reach the students or the predictions.
"""
from __future__ import annotations

import math
import re
import time

import numpy as np
import pandas as pd

NORMALISER_VERSION = "2"

# ----------------------------------------------------------------------------- answer extraction
_THINK = re.compile(r"<think>.*?</think>", re.S)
_BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
_FINAL = re.compile(r"(?:final answer|the answer)\s*(?:is|:)\s*(.+)", re.I)
_LASTNUM = re.compile(r"-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?")


def _braced(text: str, start: int) -> str | None:
    """Content of the brace group whose '{' is at text[start-1]; None if unbalanced."""
    depth, i = 1, start
    while i < len(text):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
        i += 1
    return None


def extract_answer(text: str) -> tuple[str | None, str]:
    """Final answer of one attempt and how it was found: 'boxed' (LAST complete \\boxed{...}),
    'final_phrase' ("the final answer is ..."), 'last_number', or 'none'. (generate_attempts sets 'forced' or
    'truncated' when the token cap cut the attempt off before any \\boxed{} answer.)"""
    if not text:
        return None, "none"
    t = _THINK.sub("", text)
    boxes = [_braced(t, m.end()) for m in _BOX.finditer(t)]
    boxes = [b for b in boxes if b is not None and b.strip()]
    if boxes:
        return boxes[-1].strip(), "boxed"
    m = None
    for m in _FINAL.finditer(t):
        pass
    if m is not None:
        ans = m.group(1).strip().split("\n")[0].strip().rstrip(".").strip("$ ")
        if ans:
            return ans, "final_phrase"
    nums = _LASTNUM.findall(t)
    if nums:
        return nums[-1].strip(), "last_number"
    return None, "none"


# ----------------------------------------------------------------------------- normalisation
_DROP = [r"\left", r"\right", r"\displaystyle", r"\!", r"\,", r"\;", r"\:", r"\quad", r"\qquad",
         r"\$", "$", r"\%", "%", r"^\circ", r"^{\circ}", r"\circ", r"\degree"]


def _unwrap(cmd: str, s: str) -> str:
    """Replace \\cmd{X} by X (one level, repeatedly)."""
    pat = re.compile(r"\\" + cmd + r"\s*\{")
    while True:
        m = pat.search(s)
        if not m:
            return s
        inner = _braced(s, m.end())
        if inner is None:
            return s
        s = s[:m.start()] + inner + s[m.end() + len(inner) + 1:]


def normalise(ans: str | None) -> str | None:
    """Canonical string for exact comparison. Conservative: only rewrites that never change the value."""
    if ans is None:
        return None
    s = str(ans).strip()
    for cmd in ("boxed", "fbox", "text", "textbf", "mathrm", "mathbf", "operatorname", "mbox"):
        s = _unwrap(cmd, s)
    for tok in _DROP:
        s = s.replace(tok, "")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace("−", "-")
    s = re.sub(r"\\frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", s)            # \frac35, \frac 35
    s = re.sub(r"\\frac\s*\{([^{}]*)\}\s*(\d)", r"\\frac{\1}{\2}", s)    # \frac{5}3
    s = re.sub(r"\\sqrt\s*(\d)", r"\\sqrt{\1}", s)                        # \sqrt3
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)                               # "x = 5" -> "5"
    s = re.sub(r"\s+", "", s).rstrip(".").lower()
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)                         # 1,000 -> 1000
    # mixed number 2\frac{2}{3} means 2 + 2/3 (not 2 * 2/3); same value, explicit form
    s = re.sub(r"^(-?)(\d+)\\frac\{(\d+)\}\{(\d+)\}$", r"\1(\2+\\frac{\3}{\4})", s)
    return s


# ----------------------------------------------------------------------------- numeric value
_SAFE = re.compile(r"^[0-9a-z+\-*/^().,\s]*$")
_ALLOWED_NAMES = {"sqrt", "pi", "e", "i", "log", "ln", "sin", "cos", "tan"}


def _latex_to_expr(s: str) -> str | None:
    """Very small LaTeX -> sympy-expression converter for answers. None if anything unexpected."""
    s = s.replace(r"\pi", "pi")
    for _ in range(10):                                                  # nested \frac / \sqrt
        m = re.search(r"\\frac\{", s)
        if m:
            a = _braced(s, m.end())
            if a is None or s[m.end() + len(a) + 1: m.end() + len(a) + 2] != "{":
                return None
            b = _braced(s, m.end() + len(a) + 2)
            if b is None:
                return None
            s = s[:m.start()] + f"(({a})/({b}))" + s[m.end() + len(a) + 2 + len(b) + 1:]
            continue
        m = re.search(r"\\sqrt\[([^\]]+)\]\{", s)
        if m:
            a = _braced(s, m.end())
            if a is None:
                return None
            s = s[:m.start()] + f"(({a})**(1/({m.group(1)})))" + s[m.end() + len(a) + 1:]
            continue
        m = re.search(r"\\sqrt\{", s)
        if m:
            a = _braced(s, m.end())
            if a is None:
                return None
            s = s[:m.start()] + f"sqrt({a})" + s[m.end() + len(a) + 1:]
            continue
        break
    if "\\" in s:
        return None
    s = s.replace("{", "(").replace("}", ")").replace("^", "**")
    if not _SAFE.match(s.replace("**", "^")):
        return None
    if set(re.findall(r"[a-z]+", s)) - _ALLOWED_NAMES:
        return None
    return s


_MAX_EXPONENT = 1000


def _parse(expr: str):
    """sympy expression from a whitelisted string (see _latex_to_expr); only the names below are known."""
    import sympy
    from sympy.parsing.sympy_parser import (implicit_multiplication_application, parse_expr,
                                            standard_transformations)
    tr = standard_transformations + (implicit_multiplication_application,)
    loc = {"sqrt": sympy.sqrt, "pi": sympy.pi, "e": sympy.E, "i": sympy.I, "log": sympy.log,
           "ln": sympy.log, "sin": sympy.sin, "cos": sympy.cos, "tan": sympy.tan}
    return parse_expr(expr, local_dict=loc, transformations=tr, evaluate=True)


def _exponents_ok(expr: str) -> bool:
    """False for powers that could take sympy minutes to evaluate (e.g. 9**(9**9) or 2**100000):
    nested or chained powers, or an exponent larger than _MAX_EXPONENT in absolute value."""
    i = 0
    while (j := expr.find("**", i)) != -1:
        k = j + 2
        if k < len(expr) and expr[k] in "+-":
            k += 1
        if k < len(expr) and expr[k] == "(":
            depth, end = 0, None
            for p in range(k, len(expr)):
                depth += {"(": 1, ")": -1}.get(expr[p], 0)
                if depth == 0:
                    end = p + 1
                    break
            if end is None:
                return False
        else:
            m = re.match(r"[0-9.]+|[a-z]+", expr[k:])
            if not m:
                return False
            end = k + m.end()
        op = expr[j + 2:end]
        if "**" in op or expr[end:end + 2] == "**":
            return False
        try:
            if abs(complex(_parse(op).evalf(15))) > _MAX_EXPONENT:
                return False
        except Exception:
            return False
        i = end
    return True


def numeric_value(norm: str | None) -> complex | None:
    """Numeric value of a normalised single answer, or None. Only whitelisted symbols are parsed
    (model output is never eval'd as arbitrary code)."""
    if not norm or len(norm) > 120 or "," in norm or "=" in norm:
        return None
    if re.fullmatch(r"-?\d+(\.\d+)?", norm):
        return complex(float(norm))
    expr = _latex_to_expr(norm)
    if expr is None or not _exponents_ok(expr):
        return None
    try:
        v = complex(_parse(expr).evalf(30))
        return v if all(math.isfinite(x) for x in (v.real, v.imag)) else None
    except Exception:
        return None


def _split_top(s: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for c in s:
        if c in "({[":
            depth += 1
        elif c in ")}]":
            depth -= 1
        if c == "," and depth == 0:
            out.append(cur); cur = ""
        else:
            cur += c
    return out + [cur]


def _outer_brackets(s: str) -> tuple[str | None, str]:
    """(kind, inside) for an answer list. kind is "tuple" for (..) or [..], "set" for \\{..\\}, {..} or no
    brackets, None when the brackets do not form one matching outer pair (e.g. "[1,2)" or "(1,2),(3,4)")."""
    if s.startswith("\\{") and s.endswith("\\}"):
        open_, inner, kind = "\\{", s[2:-2], "set"
    elif s[:1] in ("(", "[", "{"):
        open_, inner, kind = s[0], s[1:-1], "set" if s[0] == "{" else "tuple"
        if s[-1:] != {"(": ")", "[": "]", "{": "}"}[open_]:
            return None, s
    else:
        return "set", s
    depth = 0                                    # the outer pair must enclose everything
    for ch in inner:
        depth += 1 if ch in "([{" else -1 if ch in ")]}" else 0
        if depth < 0:
            return None, s
    return (kind, inner) if depth == 0 else (None, s)


_UNITS = {"cm", "mm", "m", "km", "in", "inch", "inches", "ft", "feet", "foot", "yd", "yards", "mi", "miles",
           "deg", "degree", "degrees", "dollars", "dollar", "cents", "cent", "s", "sec", "seconds", "min",
           "minutes", "h", "hr", "hrs", "hours", "days", "mph", "units", "unit", "cm2", "sq", "percent",
           "points", "ways", "people", "students", "kg", "g", "l", "ml"}


def rule_judge(candidate: str | None, gold: str) -> tuple[bool | None, str]:
    """True / False when the rules are sure, None when an LLM judge must decide.
    Returns (verdict, reason)."""
    if candidate is None or (isinstance(candidate, float) and math.isnan(candidate)):   # NaN: missing in a DataFrame
        return False, "no_answer"
    c, g = normalise(candidate), normalise(gold)
    if not c:
        return False, "no_answer"
    if c == g:
        return True, "exact"
    vc, vg = numeric_value(c), numeric_value(g)
    if vc is not None and vg is not None:
        ok = abs(vc - vg) <= 1e-6 * max(1.0, abs(vg))
        return ok, "numeric"
    # lists: (a,b) / [a,b] ordered; \{a,b\} and a bare "a,b" (e.g. "all possible values") unordered
    (g_kind, g_in), (_, c_in) = _outer_brackets(g), _outer_brackets(c)
    gp, cp = _split_top(g_in), _split_top(c_in)
    if g_kind is not None and len(gp) > 1 and len(gp) == len(cp):
        vals_g = [numeric_value(x) for x in gp]
        vals_c = [numeric_value(x) for x in cp]
        if all(v is not None for v in vals_g + vals_c):
            key = lambda v: (round(v.real, 9), round(v.imag, 9))
            if g_kind == "set":
                return sorted(map(key, vals_g)) == sorted(map(key, vals_c)), "numeric_set"
            return [key(v) for v in vals_g] == [key(v) for v in vals_c], "numeric_tuple"
    # gold is a plain number and the candidate is "number + unit word" (e.g. 12cm, 45degrees)
    mu = re.fullmatch(r"(-?\d+(?:\.\d+)?)([a-z]+)", c)
    if mu and mu.group(2) in _UNITS and re.fullmatch(r"-?\d+(\.\d+)?", g):
        return abs(float(mu.group(1)) - float(g)) <= 1e-6 * max(1.0, abs(float(g))), "number_with_unit"
    # gold is a plain number but the candidate is not parseable: a different answer
    if vg is not None and vc is None and re.fullmatch(r"-?\d+(\.\d+)?", g) and re.search(r"\d", c) is None:
        return False, "non_numeric_vs_number"
    return None, "undecided"


# ----------------------------------------------------------------------------- scores and thresholds
def score_problems(att: pd.DataFrame, n_agents: int) -> pd.DataFrame:
    """One row per problem from the attempts table: how many students were right, how much they wrote."""
    sizes = att.groupby("problem_id").size()
    assert (sizes == n_agents).all(), f"every problem needs {n_agents} attempts"
    g = att.groupby("problem_id", sort=False)
    return pd.DataFrame({
        "n_attempts": g.size(),
        "n_correct": g.correct.sum().astype(int),
        "n_forced": g.answer_source.agg(lambda x: int((x == "forced").sum())),
        "n_no_answer": g.answer_source.agg(lambda x: int(x.isin(["none", "truncated"]).sum())),
        "n_hit_cap": g.hit_max_tokens.sum().astype(int),
        "mean_tokens_out": g.tokens_out.mean(),
    }).reset_index()


def _log_tokens(scores: pd.DataFrame) -> np.ndarray:
    return np.log(scores.mean_tokens_out.clip(lower=1).to_numpy(float))


def fit_thresholds(scores: pd.DataFrame, rating, n_agents: int) -> dict:
    """Fit on CALIBRATION problems only.
    table[k]   expected rating when k of N students are right. Isotonic, so more students right never
               means harder; a tiny slope keeps k as the order inside flat steps.
    coef       rating ~ c0 + c1 * table[k] + c2 * log(mean tokens written)"""
    from sklearn.isotonic import IsotonicRegression
    rating = np.asarray(rating, float)
    levels = np.arange(n_agents + 1)
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(scores.n_correct, rating)
    table = iso.predict(levels) + 1e-6 * (n_agents - levels)
    X = np.column_stack([np.ones(len(scores)), table[scores.n_correct], _log_tokens(scores)])
    coef, *_ = np.linalg.lstsq(X, rating, rcond=None)
    return {"n_agents": int(n_agents), "n_calibration": int(len(scores)),
            "table": [float(v) for v in table], "coef": [float(v) for v in coef]}


def apply_thresholds(scores: pd.DataFrame, th: dict) -> pd.DataFrame:
    """Adds pred_threshold and pred. Uses no ratings."""
    t = np.asarray(th["table"])[scores.n_correct]
    c0, c1, c2 = th["coef"]
    return scores.assign(pred_threshold=t, pred=c0 + c1 * t + c2 * _log_tokens(scores))


def cross_validate_thresholds(scores: pd.DataFrame, rating, n_agents: int, k: int = 5, seed: int = 0) -> pd.DataFrame:
    """Out-of-fold predictions on the calibration problems: an honest preview that never touches test."""
    rating = np.asarray(rating, float)
    fold = np.random.default_rng(seed).permutation(len(scores)) % k
    parts = []
    for f in range(k):
        th = fit_thresholds(scores[fold != f], rating[fold != f], n_agents)
        parts.append(apply_thresholds(scores[fold == f], th))
    return pd.concat(parts).loc[scores.index]


# ----------------------------------------------------------------------------- students (GPU)
def _is_oom(e: BaseException) -> bool:
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


def _solve_batch(model, tok, enc, cfg, seed: int, log) -> list:
    """Token ids written by each student: one list of N sequences per problem. If the GPU runs out of
    memory the problems are split in half and tried again."""
    import torch
    from .modeling import _pad_left
    N = int(cfg["n_agents"])
    dec = {k: v for k, v in cfg["decoding"].items() if v is not None}
    eos = _eos_ids(tok)
    oom = False
    try:
        ids, att = _pad_left(enc, tok.pad_token_id)
        torch.manual_seed(seed)
        with torch.no_grad():
            out = model.generate(input_ids=ids.to(model.device), attention_mask=att.to(model.device),
                                 pad_token_id=tok.pad_token_id, eos_token_id=eos, num_return_sequences=N, **dec)
        new = out[:, ids.shape[1]:].tolist()
    except RuntimeError as e:
        if not _is_oom(e) or len(enc) == 1:
            raise
        oom = True
    if oom:                                   # outside the except block, so the failed tensors are freed
        torch.cuda.empty_cache()
        h = len(enc) // 2
        log(f"  out of GPU memory with {len(enc)} problems: retrying as {h} + {len(enc) - h}")
        return (_solve_batch(model, tok, enc[:h], cfg, seed, log)
                + _solve_batch(model, tok, enc[h:], cfg, seed + 1, log))
    stop = set(eos)
    seqs = [next((s[:i] for i, t in enumerate(s) if t in stop), s) for s in new]
    return [seqs[j * N:(j + 1) * N] for j in range(len(enc))]


def _eos_ids(tok) -> list[int]:
    vocab = tok.get_vocab()
    return sorted({tok.eos_token_id, tok.pad_token_id}
                  | {vocab[t] for t in ("<|im_end|>", "<|endoftext|>") if t in vocab})


def _force_answers(model, tok, prefixes: list, cfg, log=print) -> list[tuple[str | None, int]]:
    """'Time is up': continue each unfinished attempt from an open \\boxed{ and read what the student
    puts inside. Greedy. Returns (answer or None, tokens written) per prefix."""
    import torch
    from .modeling import _pad_left
    fc = cfg["forced_answer"]
    tail = tok(fc["text"], add_special_tokens=False)["input_ids"]
    out, i, size = [], 0, int(fc["batch_size"])
    while i < len(prefixes):
        chunk = [p + tail for p in prefixes[i:i + size]]
        oom = False
        try:
            ids, att = _pad_left(chunk, tok.pad_token_id)
            with torch.no_grad():
                gen = model.generate(input_ids=ids.to(model.device), attention_mask=att.to(model.device),
                                     pad_token_id=tok.pad_token_id, eos_token_id=_eos_ids(tok), do_sample=False,
                                     max_new_tokens=int(fc["max_new_tokens"]))
            new = gen[:, ids.shape[1]:]
        except RuntimeError as e:
            if not _is_oom(e) or size == 1:
                raise
            oom = True
        if oom:
            torch.cuda.empty_cache()
            size = max(1, size // 2)
            log(f"  out of GPU memory while forcing answers: batch size now {size}")
            continue
        for seq in new:
            ans = _braced(tok.decode(seq, skip_special_tokens=True), 0)
            out.append((ans.strip() if ans and ans.strip() else None, int((seq != tok.pad_token_id).sum())))
        i += len(chunk)
    return out


def generate_attempts(model, tok, rows: pd.DataFrame, cfg, problems_per_batch: int,
                      cost=None, phase: str | None = None, seed_base: int = 0, log=print,
                      on_batch=None) -> pd.DataFrame:
    """N students per problem, `problems_per_batch` problems at a time (x N sequences). Rows should be
    sorted longest first, so the worst-case memory shows up in the first batch."""
    from .modeling import _sync, encode_with_truncation
    assert cfg["input"] == "problem", "students must see the problem only (the solution contains the answer)"
    N, cap = int(cfg["n_agents"]), int(cfg["decoding"]["max_new_tokens"])
    recs = []
    for b in range(0, len(rows), problems_per_batch):
        chunk = rows.iloc[b:b + problems_per_batch]
        enc = [encode_with_truncation(tok, r, cfg, cfg["instruction"]) for _, r in chunk.iterrows()]
        _sync(); t0 = time.perf_counter()
        seqs = _solve_batch(model, tok, [e[0] for e in enc], cfg, seed_base + b, log)
        batch, unfinished = [], []
        for (_, r), e, students in zip(chunk.iterrows(), enc, seqs):
            for a, seq in enumerate(students):
                text = tok.decode(seq, skip_special_tokens=True)
                ans, src = extract_answer(text)
                hit = len(seq) >= cap
                if hit and src != "boxed":          # a stray last number is not a final answer
                    ans, src = None, "truncated"
                    unfinished.append((len(batch), e[0] + seq))
                batch.append({"problem_id": r["problem_id"], "attempt": a, "batch_seed": seed_base + b,
                              "raw_output": text, "extracted_answer": ans, "answer_source": src,
                              "tokens_in": len(e[0]), "input_truncated": e[1], "tokens_out": len(seq),
                              "tokens_forced": 0, "hit_max_tokens": hit})
        if unfinished and cfg["forced_answer"]["enabled"]:
            for (i, _), (ans, n) in zip(unfinished, _force_answers(model, tok, [p for _, p in unfinished], cfg, log)):
                batch[i]["tokens_forced"] = n
                if ans is not None:
                    batch[i].update(extracted_answer=ans, answer_source="forced")
        _sync(); dt = time.perf_counter() - t0
        for x in batch:
            x["norm_answer"] = normalise(x["extracted_answer"])
            x["latency_s"] = dt / len(batch)
            if cost is not None and phase:
                cost.add_tokens(phase, x["tokens_in"], x["tokens_out"] + x["tokens_forced"])
        recs += batch
        log(f"  solved {min(b + problems_per_batch, len(rows))}/{len(rows)} problems | batch {dt:.0f}s | "
            f"{sum(x['tokens_out'] for x in batch) / max(dt, 1e-9):.0f} tok/s | time ran out for {len(unfinished)}/{len(batch)}")
        if on_batch is not None:
            on_batch(pd.DataFrame(recs))
    return pd.DataFrame(recs)


JUDGE_SYSTEM = "You check answers to mathematics competition problems. You are strict and precise."
JUDGE_INSTRUCTION = (
    "Problem:\n{problem}\n\nReference answer: {gold}\nStudent's final answer: {cand}\n\n"
    "Is the student's final answer mathematically equivalent to the reference answer "
    "(the same value, expression or set, ignoring formatting)? Reply with YES or NO only.")


def llm_judge(model, tok, pairs: pd.DataFrame, cfg, batch_size: int, cost=None, phase=None) -> pd.DataFrame:
    """Greedy YES/NO verdicts for (problem, gold answer, candidate answer) triples.
    Only the candidate's FINAL ANSWER is shown, not the whole attempt."""
    import torch
    from .modeling import _pad_left
    jcfg = cfg["judge"]
    out = []
    for b in range(0, len(pairs), batch_size):
        chunk = pairs.iloc[b:b + batch_size]
        seqs = []
        for _, p in chunk.iterrows():
            msgs = [{"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": JUDGE_INSTRUCTION.format(
                        problem=p["problem"].strip(), gold=p["answer"], cand=p["extracted_answer"])}]
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False)
            seqs.append(tok(s, add_special_tokens=False)["input_ids"][-cfg["max_length"]:])
        ids, att = _pad_left(seqs, tok.pad_token_id)
        ids, att = ids.to(model.device), att.to(model.device)
        with torch.no_grad():
            gen = model.generate(input_ids=ids, attention_mask=att, pad_token_id=tok.pad_token_id,
                                 do_sample=False, max_new_tokens=int(jcfg["max_new_tokens"]))
        new = gen[:, ids.shape[1]:]
        for i in range(len(chunk)):
            text = tok.decode(new[i], skip_special_tokens=True).strip()
            up = _THINK.sub("", text).strip().upper()
            verdict = True if up.startswith("YES") else (False if up.startswith("NO") else None)
            out.append({"judge_raw_output": text, "llm_verdict": verdict})
            if cost is not None and phase:
                cost.add_tokens(phase, len(seqs[i]), int((new[i] != tok.pad_token_id).sum()))
    return pd.DataFrame(out, index=pairs.index)


def apply_rule_judge(att: pd.DataFrame, gold_answers: pd.Series) -> pd.DataFrame:
    """Adds rule_verdict / rule_reason. gold_answers: Series indexed by problem_id."""
    att = att.copy()
    res = [rule_judge(a, gold_answers[p]) for p, a in zip(att.problem_id, att.extracted_answer)]
    att["rule_verdict"] = [r[0] for r in res]
    att["rule_reason"] = [r[1] for r in res]
    return att


def finalise_verdicts(att: pd.DataFrame) -> pd.DataFrame:
    """correct = rule verdict if decided, else the LLM verdict (an unparseable judge reply = wrong)."""
    att = att.copy()
    if "llm_verdict" not in att:
        att["llm_verdict"] = None
    rv = att.rule_verdict.astype(object)
    att["correct"] = [bool(r) if r is not None and not (isinstance(r, float) and np.isnan(r))
                      else bool(l) if l is not None and not (isinstance(l, float) and np.isnan(l)) else False
                      for r, l in zip(rv, att.llm_verdict.astype(object))]
    att["judged_by"] = np.where(rv.isna(), "llm", "rules")
    return att
