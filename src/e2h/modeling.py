"""GPU code shared by the prompting, probing, fine-tuning and instruction-tuning notebooks.

Nothing here runs on import; torch / transformers / peft are imported lazily so the CPU-only
notebooks (00, 01, 04, 07a, 07b, 08) do not need them.

Model: the single study backbone in shared.model.id (Qwen/Qwen3.5-9B, enforced by
config._validate). Same dtype, quantisation, attention implementation and chat template for every
estimator.

Architecture notes (Qwen3.5 / Qwen3.8 family, model_type "qwen3_5"):
* The checkpoint is a vision-language model (Qwen3_5ForConditionalGeneration). We only use text, so
  the TEXT model is loaded and the vision tower is never used.
* Hybrid layers: 3 Gated-DeltaNet (linear attention) blocks then 1 gated full-attention block,
  repeated. LoRA therefore targets the projections of BOTH layer types plus the MLP.
* Vocabulary is 248,320 and embeddings are untied, so full-sequence logits are huge
  (2,048 tokens x 248k x 2 bytes = 1 GB per sequence). Every forward that does not need all
  logits passes logits_to_keep, and SFT uses LEFT padding so the answer tokens are always the last
  positions.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from .data import build_chat
from .parsing import parse_rating


# ----------------------------------------------------------------------------- loading
def _torch():
    import torch
    return torch


def _sync():
    torch = _torch()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_tokenizer(cfg, padding_side="left"):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model"]["id"], revision=cfg["model"].get("revision"))
    tok.padding_side = padding_side
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _quant_kwargs(cfg):
    torch = _torch()
    q = cfg["model"].get("quantization", "none")
    kw = {"dtype": getattr(torch, cfg["model"]["dtype"]),
          "attn_implementation": cfg["model"].get("attn_implementation", "sdpa"),
          "revision": cfg["model"].get("revision"), "device_map": "auto"}
    if q == "4bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=getattr(torch, cfg["model"]["dtype"]),
            # output layers stay in bf16: lm_head for generation, score = the new regression head
            llm_int8_skip_modules=["lm_head", "score"])
    elif q != "none":
        raise ValueError(q)
    return kw


def load_causal_lm(cfg):
    """Text-only causal LM (Qwen3_5ForCausalLM for the qwen3_5 checkpoints: the vision tower is not loaded)."""
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(cfg["model"]["id"], **_quant_kwargs(cfg))
    model.eval()
    return model


def load_regression_model(cfg, tok):
    """Text backbone + a new linear `score` head on the LAST non-pad token (no lm_head is loaded)."""
    from transformers import AutoModelForSequenceClassification
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"]["id"], num_labels=1, problem_type="regression", **_quant_kwargs(cfg))
    # the head pools the rightmost non-pad token; qwen3_5 reads pad_token_id from the TEXT config
    model.config.pad_token_id = tok.pad_token_id
    model.config.get_text_config().pad_token_id = tok.pad_token_id
    # The sequence-classification class wraps the full vision-language model; the vision tower is
    # never used for text and only costs memory (~0.4-0.9 GB), so drop it (outputs are unchanged).
    if hasattr(getattr(model, "model", None), "visual"):
        del model.model.visual
        _torch().cuda.empty_cache() if _torch().cuda.is_available() else None
    return model


def text_config(model):
    cfg = model.config
    return getattr(cfg, "text_config", None) or cfg


def check_architecture(model, cfg, smoke: bool = False) -> tuple[int, int]:
    """Number of hidden states (n_layers + 1) and hidden size; asserts they match the config."""
    tc = text_config(model)
    n_layers, hidden = tc.num_hidden_layers, tc.hidden_size
    if not smoke:
        exp = (cfg["model"].get("n_layers"), cfg["model"].get("hidden_size"))
        assert (n_layers, hidden) == exp, f"loaded {cfg['model']['id']} has {(n_layers, hidden)}, config expects {exp}"
    return n_layers + 1, hidden


def sft_loss(model, ids, att, labels, keep: int):
    """Next-token loss on the answer tokens only, computing logits for the last `keep` positions.
    Requires LEFT padding, so every sequence ends with its answer. Labels are -100 elsewhere."""
    torch = _torch()
    out = model(input_ids=ids, attention_mask=att, logits_to_keep=keep + 1)
    logits = out.logits[:, :-1].float()                       # positions L-keep-1 .. L-2 predict L-keep .. L-1
    tgt = labels[:, -keep:]
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)


def resolved_revision(model) -> str | None:
    return getattr(model.config, "_commit_hash", None)


def count_params(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


# ----------------------------------------------------------------------------- inputs
def chat_string(tok, row, cfg, instruction=None) -> str:
    return tok.apply_chat_template(build_chat(row, cfg, instruction), tokenize=False,
                                   add_generation_prompt=True,
                                   enable_thinking=cfg["model"].get("enable_thinking", False))


def encode_with_truncation(tok, row, cfg, instruction=None) -> tuple[list[int], bool]:
    """Token ids of the full chat prompt. If it exceeds max_length, the SOLUTION is shortened first,
    then the problem, so the instruction and the assistant header are never cut off."""
    max_len = cfg["max_length"]
    ids = tok(chat_string(tok, row, cfg, instruction), add_special_tokens=False)["input_ids"]
    if len(ids) <= max_len:
        return ids, False
    row = dict(row)
    min_keep = 10
    for field in (["solution"] if cfg["input"] == "problem_solution" else []) + ["problem"]:
        for _ in range(20):                      # bounded: each pass must shorten the field
            if len(ids) <= max_len:
                break
            field_ids = tok(row[field], add_special_tokens=False)["input_ids"]
            keep = max(min_keep, len(field_ids) - (len(ids) - max_len) - 8)
            if keep >= len(field_ids):           # cannot shrink this field further -> next field
                break
            row[field] = tok.decode(field_ids[:keep]) + " ..."
            ids = tok(chat_string(tok, row, cfg, instruction), add_special_tokens=False)["input_ids"]
    if len(ids) > max_len:
        # Last resort (fixed template alone is too long): keep the head and the last 64 tokens,
        # so the instruction and the assistant header the model answers from survive.
        tail = 64
        ids = ids[:max_len - tail] + ids[-tail:]
    return ids, True


def _pad_left(seqs, pad_id):
    torch = _torch()
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s); att[i, L - len(s):] = 1
    return ids, att


def _pad_left_labels(seqs, label_seqs, pad_id):
    """Left-pad ids and labels together (labels -100 on padding)."""
    torch = _torch()
    ids, att = _pad_left(seqs, pad_id)
    lab = torch.full(ids.shape, -100, dtype=torch.long)
    L = ids.shape[1]
    for i, l in enumerate(label_seqs):
        lab[i, L - len(l):] = torch.tensor(l)
    return ids, att, lab


def _pad_right(seqs, pad_id, label_seqs=None):
    torch = _torch()
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    lab = torch.full((len(seqs), L), -100, dtype=torch.long) if label_seqs is not None else None
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1
        if lab is not None:
            lab[i, :len(s)] = torch.tensor(label_seqs[i])
    return ids, att, lab


# ----------------------------------------------------------------------------- generation
def scale_token_ids(tok, lo: int, hi: int) -> dict[int, int]:
    """Token id of each rating on the scale; only valid if each rating is ONE token."""
    out = {}
    for v in range(lo, hi + 1):
        ids = tok(str(v), add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            return {}
        out[v] = ids[0]
    return out


def decimal_token_ids(tok) -> dict:
    """Token ids of the digits 0-9 and of '.', for reading a '0.dd' answer digit by digit.
    Empty if any of them is not ONE token (then the expected decimal rating cannot be computed)."""
    digits = scale_token_ids(tok, 0, 9)
    dot = tok(".", add_special_tokens=False)["input_ids"]
    if not digits or len(dot) != 1:
        return {}
    return {"digits": digits, "dot": dot[0]}


def expected_decimal_rating(scores, new, ids: dict) -> tuple[np.ndarray, np.ndarray]:
    """Probability-weighted value of a greedy 'd.dd' answer in [0, 1] (the instruct(E) variant).

    Generation steps: 0 = units digit ('0' or '1'), 1 = '.', 2 = tenths, 3 = hundredths. At each step
    the probabilities are renormalised over the digit tokens, and
        value = P(1) * 1.00 + P(0) * (E[tenths] / 10 + E[hundredths] / 100)
    with P(0) + P(1) = 1 at step 0. The hundredths distribution is the one the model gave after its
    greedy tenths digit (one generation pass; no extra forward). Defined only when the greedy text
    starts with '0.' and a digit; NaN otherwise. Also returns the smallest digit probability mass
    across steps 0, 2 and 3 (close to 1 = the model really answered with digits)."""
    torch = _torch()
    n = new.shape[0]
    val, mass = np.full(n, np.nan), np.full(n, np.nan)
    if not ids or len(scores) < 4 or new.shape[1] < 3:
        return val, mass
    d_ids = list(ids["digits"].values())                         # ordered 0..9
    d_vals = torch.arange(10, dtype=torch.float)
    units, tenths, hundredths = (torch.softmax(scores[t].float(), dim=-1)[:, d_ids].cpu() for t in (0, 2, 3))
    new = new.cpu()
    for i in range(n):
        if not (int(new[i, 0]) == d_ids[0] and int(new[i, 1]) == ids["dot"] and int(new[i, 2]) in d_ids):
            continue
        p01 = units[i, :2]                                       # P('0'), P('1') at the units step
        p1 = p01[1] / p01.sum().clamp_min(1e-12)
        e_t = (tenths[i] * d_vals).sum() / tenths[i].sum().clamp_min(1e-12)
        e_h = (hundredths[i] * d_vals).sum() / hundredths[i].sum().clamp_min(1e-12)
        val[i] = float(p1 * 1.0 + (1 - p1) * (e_t / 10 + e_h / 100))
        mass[i] = float(min(p01.sum(), tenths[i].sum(), hundredths[i].sum()))
    return val, mass


def generate_ratings(model, tok, rows: pd.DataFrame, cfg, instruction: str, lo: float, hi: float,
                     decoding: dict, batch_size: int, expected_scale: dict | None = None,
                     cost=None, phase: str | None = None, expected_decimal: dict | None = None) -> pd.DataFrame:
    """Greedy (or sampled) generation for each row. Returns raw text, parsed value, parse flag,
    tokens in/out, per-batch latency share and, optionally, a probability-weighted expected rating:
    * expected_scale (prompting): over single-token scale values at the FIRST generated position;
    * expected_decimal (instruct, ids from decimal_token_ids): over the digits of a '0.dd' answer,
      see expected_decimal_rating. Where it is undefined (e.g. the greedy answer is '1.00') the
      greedy value is used if it parsed, and `expected_fallback` is True."""
    torch = _torch()
    recs = []
    enc = [encode_with_truncation(tok, r, cfg, instruction) for _, r in rows.iterrows()]
    gen_kw = {k: v for k, v in decoding.items() if v is not None}
    want_scores = bool(expected_scale) or bool(expected_decimal)
    for b in range(0, len(rows), batch_size):
        chunk = enc[b:b + batch_size]
        ids, att = _pad_left([c[0] for c in chunk], tok.pad_token_id)
        ids, att = ids.to(model.device), att.to(model.device)
        _sync(); t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=att, pad_token_id=tok.pad_token_id,
                                 eos_token_id=sorted({tok.eos_token_id, tok.pad_token_id}),
                                 return_dict_in_generate=True, output_scores=want_scores, **gen_kw)
        _sync(); dt = time.perf_counter() - t0
        new = out.sequences[:, ids.shape[1]:]
        if expected_scale:
            probs = torch.softmax(out.scores[0].float(), dim=-1)
            vals = torch.tensor(list(expected_scale.keys()), dtype=torch.float, device=probs.device)
            sub = probs[:, list(expected_scale.values())]
            mass = sub.sum(-1)
            expected = ((sub * vals).sum(-1) / mass.clamp_min(1e-12)).cpu().numpy()
            mass = mass.cpu().numpy()
        elif expected_decimal:
            expected, mass = expected_decimal_rating(out.scores, new, expected_decimal)
        for i in range(len(chunk)):
            seq = new[i]
            n_out = int((seq != tok.pad_token_id).sum())
            text = tok.decode(seq, skip_special_tokens=True)
            v, ok, why = parse_rating(text, lo, hi)
            rec = {"raw_output": text, "pred_parsed": v, "parse_ok": ok, "parse_reason": why,
                   "tokens_in": len(chunk[i][0]), "tokens_out": n_out, "truncated": chunk[i][1],
                   "latency_s": dt / len(chunk)}
            if expected_scale:
                rec["pred_expected"] = float(expected[i]); rec["scale_mass"] = float(mass[i])
            elif expected_decimal:
                fallback = not np.isfinite(expected[i])
                rec["pred_expected"] = (v if ok else np.nan) if fallback else float(expected[i])
                rec["scale_mass"] = float(mass[i]); rec["expected_fallback"] = fallback
            recs.append(rec)
            if cost is not None and phase:
                cost.add_tokens(phase, rec["tokens_in"], n_out)
    out = pd.DataFrame(recs, index=rows.index)
    out.insert(0, "problem_id", rows["problem_id"].to_numpy())
    return out


# ----------------------------------------------------------------------------- hidden states
def extract_hidden_states(model, tok, rows: pd.DataFrame, cfg, batch_size: int, layers=None,
                          poolings=("last", "mean"), out_arrays: dict | None = None,
                          row_offset: int = 0) -> list[dict]:
    """For every row, every layer in `layers` (0 = embeddings, 1..n_layers = blocks) and every pooling:
    'last' = hidden state of the last prompt token (the assistant-header token the model would
    answer from), 'mean' = mean over non-pad tokens. Written into out_arrays[pooling][row, layer]."""
    torch = _torch()
    info = []
    enc = [encode_with_truncation(tok, r, cfg, None) for _, r in rows.iterrows()]
    for b in range(0, len(rows), batch_size):
        chunk = enc[b:b + batch_size]
        ids, att = _pad_left([c[0] for c in chunk], tok.pad_token_id)
        ids, att = ids.to(model.device), att.to(model.device)
        with torch.no_grad():
            # logits_to_keep=1: the full-sequence logits (vocab 248k) are never materialised
            hs = model(input_ids=ids, attention_mask=att, output_hidden_states=True, logits_to_keep=1).hidden_states
        L = range(len(hs)) if layers in (None, "all") else layers
        m = att.unsqueeze(-1).to(hs[0].dtype)
        for li, l in enumerate(L):
            h = hs[l]
            if "last" in poolings:
                out_arrays["last"][row_offset + b: row_offset + b + len(chunk), li] = h[:, -1].float().cpu().numpy()
            if "mean" in poolings:
                mean = (h.to(m.device) * m).sum(1) / m.sum(1)
                out_arrays["mean"][row_offset + b: row_offset + b + len(chunk), li] = mean.float().cpu().numpy()
        for c in chunk:
            info.append({"tokens_in": len(c[0]), "truncated": c[1]})
        del hs
    return info


# ----------------------------------------------------------------------------- LoRA training
def add_lora(model, lora_cfg: dict, task_type: str, quantized: bool, gradient_checkpointing: bool):
    """Same LoRA setup for 4-bit and full-precision bases.

    We deliberately do NOT call peft.prepare_model_for_kbit_training: it casts every non-quantised
    weight to fp32, and with a 248k vocabulary that doubles the untied embeddings and lm_head
    (+4 GB for Qwen3.5-9B, +5 GB for Qwen3.8-27B). Instead the frozen base stays in bf16, only the
    trainable LoRA weights and the regression head are fp32, and fp32 trainable modules cast their
    bf16 inputs. `quantized` is kept for the record; the setup is identical either way."""
    from peft import LoraConfig, get_peft_model
    torch = _torch()
    for p in model.parameters():
        p.requires_grad_(False)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.config.use_cache = False
    pc = LoraConfig(r=lora_cfg["r"], lora_alpha=lora_cfg["alpha"], lora_dropout=lora_cfg["dropout"],
                    target_modules=lora_cfg["target_modules"],
                    modules_to_save=lora_cfg.get("modules_to_save") or None, task_type=task_type)
    model = get_peft_model(model, pc)
    for p in model.parameters():          # fp32 master copy for the small trainable set
        if p.requires_grad:
            p.data = p.data.float()
    # modules_to_save (e.g. the regression head `score`) are fp32 but receive bf16 hidden states
    def _to_fp32(_m, args):
        return tuple(a.float() if torch.is_tensor(a) and a.is_floating_point() else a for a in args)
    for name, mod in model.named_modules():
        if type(mod).__name__ == "ModulesToSaveWrapper":
            mod.register_forward_pre_hook(_to_fp32)
    return model


def train_loop(model, train_batches, n_train_batches: int, loss_fn, eval_fn, mcfg: dict, cost, log=print,
               head_param_filter=None, save_dir=None):
    """Generic LoRA loop: AdamW, cosine schedule with warmup, grad accumulation, clipping,
    evaluation on VAL after each epoch, keeps the best adapter by `eval_fn` (higher is better).

    train_batches(epoch) -> iterator of batches; loss_fn(model, batch) -> scalar loss;
    eval_fn(model) -> dict with key 'val_spearman'.
    """
    torch = _torch()
    from transformers import get_cosine_schedule_with_warmup
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    head = [p for n, p in params if head_param_filter and head_param_filter(n)]
    body = [p for n, p in params if not (head_param_filter and head_param_filter(n))]
    groups = [{"params": body, "lr": mcfg["learning_rate"]}]
    if head:
        groups.append({"params": head, "lr": mcfg.get("head_learning_rate", mcfg["learning_rate"])})
    opt = torch.optim.AdamW(groups, weight_decay=mcfg["weight_decay"])
    steps_per_epoch = math.ceil(n_train_batches / mcfg["grad_accum_steps"])
    total = steps_per_epoch * mcfg["num_epochs"]
    sched = get_cosine_schedule_with_warmup(opt, int(mcfg["warmup_ratio"] * total), total)
    history, best = [], (-np.inf, None)
    step = 0
    for epoch in range(mcfg["num_epochs"]):
        model.train()
        with cost.phase(f"train_epoch{epoch}", "one_off"):
            opt.zero_grad(set_to_none=True)
            for i, batch in enumerate(train_batches(epoch)):
                loss = loss_fn(model, batch) / mcfg["grad_accum_steps"]
                loss.backward()
                if (i + 1) % mcfg["grad_accum_steps"] == 0 or i + 1 == n_train_batches:
                    torch.nn.utils.clip_grad_norm_([p for _, p in params], mcfg["max_grad_norm"])
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
                    if step % 10 == 0:
                        log(f"epoch {epoch} step {step}/{total} loss {loss.item() * mcfg['grad_accum_steps']:.4f}")
        model.eval()
        if eval_fn is None:
            # CV runs: fixed number of epochs (taken from the main run), no selection on held-out data
            history.append({"epoch": epoch})
            if epoch == mcfg["num_epochs"] - 1:
                best = (np.nan, epoch)
                if save_dir is not None:
                    model.save_pretrained(save_dir)
            continue
        with cost.phase(f"val_epoch{epoch}", "one_off"):     # model selection is part of training cost
            ev = eval_fn(model)
        ev["epoch"] = epoch
        history.append(ev)
        log(f"epoch {epoch}: {ev}")
        # A NaN val rho (constant or all-unparseable predictions) never beats a finite one, but the
        # first epoch is always saved so there is always an adapter to restore.
        score = ev["val_spearman"] if np.isfinite(ev["val_spearman"]) else -np.inf
        if best[1] is None or score > best[0]:
            best = (score, epoch)
            if save_dir is not None:
                model.save_pretrained(save_dir)
    return history, best


def restore_adapter(model, save_dir):
    """Load the best-epoch adapter (and modules_to_save, e.g. the regression head) back into `model`."""
    from pathlib import Path
    from peft.utils import set_peft_model_state_dict
    from safetensors.torch import load_file
    sd = load_file(str(Path(save_dir) / "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model, sd)
    unexpected = getattr(res, "unexpected_keys", [])
    if unexpected:
        raise RuntimeError(f"adapter keys not loaded: {unexpected[:5]}")
    return model
