"""Blind solve, then judge: the `agents` estimator (notebook 09_agents).

N solver attempts per problem from the study backbone (sampling, thinking off). The solvers see the
PROBLEM ONLY. A judge compares each attempt's final answer with the dataset's `answer` field:
rules first (exact / normalised / numeric match, CPU), then the same backbone as a YES/NO judge,
only for the pairs the rules cannot settle. The answer key is used by the judge alone.

Difficulty scores per problem (all recomputable from extra/attempts.parquet, no GPU):
    pred        smoothed log-odds of failure  log((N - k + 0.5) / (k + 0.5))   (primary)
    pred_fail   failure rate 1 - k/N           (same ranks as pred; differs only for Pearson r)
    pred_agree  1 - share of the most common final answer (needs NO answer key)
    pred_tokens mean output tokens per attempt
    pred_combo  failure rate, ties broken by disagreement, then by tokens (strictly lexicographic)
k = number of attempts judged correct, N = number of attempts.

Nothing in this module uses the contest, the rating or the solution: they never reach the solvers
or the scores.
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
    'final_phrase' ("the final answer is ..."), 'last_number', or 'none'. (generate_attempts sets 'truncated' when the cap cut the attempt off
    before any \\boxed{} answer.)"""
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


# ----------------------------------------------------------------------------- scores
def score_problems(att: pd.DataFrame, n_agents: int, max_new_tokens: int) -> pd.DataFrame:
    """One row per problem from the attempts table (columns problem_id, correct, norm_answer,
    tokens_out, hit_max_tokens, answer_source)."""
    N = n_agents
    rows = []
    for pid, g in att.groupby("problem_id", sort=False):
        k = int(g.correct.sum())
        n = len(g)
        assert n == N, f"{pid}: {n} attempts, expected {N}"
        # missing answers never agree with anything (each counts as its own answer)
        answers = [a if isinstance(a, str) and a else f"__none{i}" for i, a in enumerate(g.norm_answer)]
        modal = pd.Series(answers).value_counts().iloc[0] / N
        fail = 1 - k / N
        agree = 1 - modal
        tok = float(g.tokens_out.mean())
        rows.append({
            "problem_id": pid, "n_attempts": n, "n_correct": k,
            "n_parsed": int((~g.answer_source.isin(["none", "truncated"])).sum()),
            "n_boxed": int((g.answer_source == "boxed").sum()),
            "n_truncated": int(g.hit_max_tokens.sum()), "modal_share": modal,
            "mean_tokens_out": tok,
            "pred": math.log((N - k + 0.5) / (k + 0.5)),
            "pred_fail": fail, "pred_agree": agree, "pred_tokens": tok,
            # lexicographic: fail steps are 1/N; the tie-breakers add < 1/N in total
            "pred_combo": fail + (agree + min(tok / max_new_tokens, 1.0) / (2 * N)) / (2 * N),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- generation (GPU)
def solver_messages(row, cfg) -> list[dict]:
    from .data import build_chat
    assert cfg["input"] == "problem", "solvers must see the problem only (the solution contains the answer)"
    return build_chat(row, cfg, cfg["instruction"])


def generate_attempts(model, tok, rows: pd.DataFrame, cfg, problems_per_batch: int,
                      cost=None, phase: str | None = None, seed_base: int = 0, log=print,
                      on_batch=None) -> pd.DataFrame:
    """N sampled attempts per problem (num_return_sequences = N), `problems_per_batch` problems per
    generate() call, i.e. problems_per_batch * N sequences. Rows should be pre-sorted (longest
    first: worst-case memory shows up in the first batch and padding is reduced)."""
    import torch
    from .modeling import _pad_left, _sync, encode_with_truncation
    N = int(cfg["n_agents"])
    dec = {k: v for k, v in cfg["decoding"].items() if v is not None}
    max_new = int(dec["max_new_tokens"])
    eos = sorted({tok.eos_token_id, tok.pad_token_id} | set(
        tok.convert_tokens_to_ids([t for t in ("<|im_end|>", "<|endoftext|>") if t in tok.get_vocab()])))
    instr = cfg["instruction"]
    recs = []
    for b in range(0, len(rows), problems_per_batch):
        chunk = rows.iloc[b:b + problems_per_batch]
        enc = [encode_with_truncation(tok, r, cfg, instr) for _, r in chunk.iterrows()]
        ids, att = _pad_left([e[0] for e in enc], tok.pad_token_id)
        ids, att = ids.to(model.device), att.to(model.device)
        batch_seed = seed_base + b
        torch.manual_seed(batch_seed)
        _sync(); t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=att, pad_token_id=tok.pad_token_id,
                                 eos_token_id=eos, num_return_sequences=N, **dec)
        _sync(); dt = time.perf_counter() - t0
        new = out[:, ids.shape[1]:]
        for j, (_, r) in enumerate(chunk.iterrows()):
            for a in range(N):
                seq = new[j * N + a]
                n_out = int((~torch.isin(seq, torch.tensor(eos, device=seq.device))).sum())
                hit = n_out >= max_new
                text = tok.decode(seq, skip_special_tokens=True)
                ans, src = extract_answer(text)
                if hit and src != "boxed":
                    # cut off mid-reasoning: a stray last number is not a final answer -> counted wrong
                    ans, src = None, "truncated"
                recs.append({"problem_id": r["problem_id"], "attempt": a, "batch_seed": batch_seed,
                             "raw_output": text, "extracted_answer": ans, "answer_source": src,
                             "norm_answer": normalise(ans), "tokens_in": len(enc[j][0]),
                             "input_truncated": enc[j][1], "tokens_out": n_out, "hit_max_tokens": hit,
                             "latency_s": dt / (len(chunk) * N)})
                if cost is not None and phase:
                    cost.add_tokens(phase, len(enc[j][0]), n_out)   # prompt is re-encoded for every attempt
        done = min(b + problems_per_batch, len(rows))
        log(f"  solved {done}/{len(rows)} problems | batch {dt:.0f}s | "
            f"{int(sum(x['tokens_out'] for x in recs[-len(chunk) * N:])) / max(dt, 1e-9):.0f} tok/s")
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
