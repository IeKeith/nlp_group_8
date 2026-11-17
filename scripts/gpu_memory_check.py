"""Measure peak GPU memory of every GPU step at the WORST case, before launching real runs.

Run on the GPU you will use (e.g. the 24 GB MIG slice):
    python scripts/gpu_memory_check.py                         # the study backbone from the config
    python scripts/gpu_memory_check.py --model Qwen/Qwen3.8-27B --n-layers 64 --hidden 5120

Each step loads the model the way the notebooks do (same config: 4-bit NF4, LoRA targets, gradient
checkpointing, max_length) and runs it on the LONGEST problem + solution inputs, truncated to
max_length. Steps:
  finetune   regression head + LoRA, 2 optimiser steps at per_device_batch_size
  instruct   causal LM + LoRA, 2 steps of the answer-only loss at per_device_batch_size
  extract    hidden states of all layers, one batch of inference_batch_size
  generate   greedy generation of 8 tokens, one batch of inference_batch_size
Verdict per step: OK if peak allocated < 90% of the device's total memory (headroom for the
allocator and fragmentation). Nothing is written to runs/.

--cpu runs the same code on CPU without quantisation (only to test this script on a tiny model).
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from e2h import modeling as M  # noqa: E402
from e2h.config import load_config  # noqa: E402
from e2h.data import load_split  # noqa: E402


def peak_gb():
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else float("nan")


def reset():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="HF id; default = shared.model.id")
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--steps", nargs="+", default=["finetune", "instruct", "extract", "generate"])
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    ov = {"input": "problem_solution"}
    if a.model:
        ov["model"] = {"id": a.model}
        ov["allow_other_model_for_debug"] = True
        if a.n_layers:
            ov["model"]["n_layers"] = a.n_layers
        if a.hidden:
            ov["model"]["hidden_size"] = a.hidden
    if a.max_length:
        ov["max_length"] = a.max_length
    if a.cpu:
        ov.setdefault("model", {}).update({"quantization": "none", "dtype": "float32"})

    total = torch.cuda.mem_get_info()[1] / 2**30 if torch.cuda.is_available() else float("nan")
    print(f"device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} | total {total:.1f} GiB")
    results = []

    base = load_config("finetune", ov)
    df = load_split(base)
    tok = M.load_tokenizer(base, padding_side="left")
    tr = df[df.split == "train"].assign(n=lambda d: d.problem.str.len() + d.solution.str.len())
    longest = tr.sort_values("n", ascending=False).head(max(base["inference_batch_size"], 4))
    print(f"model {base['model']['id']} | quantization {base['model']['quantization']} | max_length {base['max_length']}")

    def record(step, t0, extra=""):
        pk = peak_gb()
        ok = "OK" if (np.isnan(total) or pk < 0.9 * total) else "TOO BIG"
        results.append((step, pk, ok, extra))
        print(f"  {step:9s} peak {pk:6.2f} GiB  {ok}  ({time.perf_counter() - t0:.1f}s) {extra}", flush=True)

    if "finetune" in a.steps:
        reset(); t0 = time.perf_counter()
        cfg = load_config("finetune", ov)
        rtok = M.load_tokenizer(cfg, padding_side="right")
        model = M.load_regression_model(cfg, rtok)
        model = M.add_lora(model, cfg["lora"], "SEQ_CLS", cfg["model"]["quantization"] == "4bit", cfg["gradient_checkpointing"])
        seqs = [M.encode_with_truncation(rtok, r, cfg)[0] for _, r in longest.iterrows()]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
        bs = cfg["per_device_batch_size"]
        for _ in range(2):
            ids, att, _ = M._pad_right(seqs[:bs], rtok.pad_token_id)
            out = model(input_ids=ids.to(model.device), attention_mask=att.to(model.device)).logits.float()
            out.pow(2).mean().backward(); opt.step(); opt.zero_grad(set_to_none=True)
        record("finetune", t0, f"batch {bs} x {ids.shape[1]} tokens, trainable {M.count_params(model)[0]:,}")
        del model, opt

    if "instruct" in a.steps:
        reset(); t0 = time.perf_counter()
        cfg = load_config("instruct", ov)
        model = M.load_causal_lm(cfg)
        model = M.add_lora(model, cfg["lora"], "CAUSAL_LM", cfg["model"]["quantization"] == "4bit", cfg["gradient_checkpointing"])
        model.train()
        end = tok.convert_tokens_to_ids("<|im_end|>")
        seqs, labs = [], []
        for _, r in longest.iterrows():
            p = M.encode_with_truncation(tok, r, cfg, cfg["instruction"])[0]
            ans = tok("0.43", add_special_tokens=False)["input_ids"] + [end]
            seqs.append(p + ans); labs.append([-100] * len(p) + ans)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
        bs = cfg["per_device_batch_size"]
        for _ in range(2):
            ids, att, lab = M._pad_left_labels(seqs[:bs], labs[:bs], tok.pad_token_id)
            keep = max(sum(t != -100 for t in l) for l in labs[:bs])
            M.sft_loss(model, ids.to(model.device), att.to(model.device), lab.to(model.device), keep).backward()
            opt.step(); opt.zero_grad(set_to_none=True)
        record("instruct", t0, f"batch {bs} x {ids.shape[1]} tokens")
        del model, opt

    if "extract" in a.steps or "generate" in a.steps:
        cfg = load_config("probe", ov)
        reset(); t0 = time.perf_counter()
        model = M.load_causal_lm(cfg)
        n_states, hidden = M.check_architecture(model, cfg, smoke=a.cpu)
        rows = longest.head(cfg["inference_batch_size"])
        if "extract" in a.steps:
            arrays = {p: np.zeros((len(rows), n_states, hidden), np.float16) for p in cfg["pooling"]}
            M.extract_hidden_states(model, tok, rows, cfg, cfg["inference_batch_size"], layers="all",
                                    poolings=tuple(cfg["pooling"]), out_arrays=arrays)
            record("extract", t0, f"batch {len(rows)}, {n_states} hidden states x {hidden}")
        if "generate" in a.steps:
            reset(); t0 = time.perf_counter()
            pcfg = load_config("prompting", ov)
            M.generate_ratings(model, tok, rows, pcfg, pcfg["instruction"].format(scale_min=1, scale_max=9), 1, 9,
                               pcfg["decoding"], pcfg["inference_batch_size"],
                               expected_scale=M.scale_token_ids(tok, 1, 9))
            record("generate", t0, f"batch {len(rows)}")
        del model

    print("\nSUMMARY", base["model"]["id"])
    for step, pk, ok, extra in results:
        print(f"  {step:9s} {pk:6.2f} GiB / {total:.1f} GiB  {ok}")
    if any(ok != "OK" for _, _, ok, _ in results):
        print("At least one step does not fit: lower per_device_batch_size / inference_batch_size or "
              "max_length in configs/experiment.yaml, or use the smaller backbone.")


if __name__ == "__main__":
    main()
