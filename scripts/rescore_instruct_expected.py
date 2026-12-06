"""Add instruct(E) (`pred_expected`) to finished instruct runs WITHOUT retraining.

instruct(E) needs the model's digit probabilities, so it cannot be computed from saved predictions,
but it can be from the saved best-epoch LoRA adapter (runs/<run_id>/extra/adapter). This script
loads the base model + that adapter, runs the same greedy val/test generation as 06 with
record_expected_rating on, and writes a NEW run (run folders are write-once):

    runs/instruct-<P|PS>-tf100-s1234-final-<hash>-rescored-<time>/

* predictions: everything from the new greedy pass (pred, raw_output, ..., pred_expected,
  scale_mass, expected_fallback). Agreement of the greedy text with the old run is printed.
* cost.json: the old run's training + selection phases (one_off) and the NEW inference phases
  (test = per_problem, so the cost includes the scores needed for instruct(E)).
* meta.json: best_epoch / val_spearman_at_selection from the old run, plus rescored_from.
07 keeps the newest run per condition, so the rescored run supersedes the old one automatically.

Only full-data runs are needed (07 reports variants for tf100 only). Run on the GPU cluster, with
NO other GPU job running:

    cd ~/e2h_project && source finetune/bin/activate
    python scripts/rescore_instruct_expected.py --dry-run     # shows which runs it would use
    nohup python scripts/rescore_instruct_expected.py > logs/rescore_instruct.txt 2>&1 &

By default it picks, per input, the newest complete instruct/final/tf100 run that has an adapter
and was made with the current split file. Or pass run ids: --runs <run_id> [<run_id> ...]
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from e2h import modeling as M  # noqa: E402
from e2h.config import load_config  # noqa: E402
from e2h.cost import CostTracker  # noqa: E402
from e2h.data import file_sha256, load_split  # noqa: E402
from e2h.runs import RunWriter, list_runs  # noqa: E402

# keys that may differ between the old run's config and the current one (nothing that changes training)
ALLOWED_DIFF = {"record_expected_rating", "split_file", "split_version"}


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, p + k + "."))
        else:
            out[p + k] = v
    return out


def pick_runs(run_ids):
    runs = list_runs(ROOT / "runs")
    runs = runs[(runs.method == "instruct")]
    if run_ids:
        sel = runs[runs.run_id.isin(run_ids)]
        missing = set(run_ids) - set(sel.run_id)
        if missing:
            sys.exit(f"not found (or not complete): {sorted(missing)}")
        return sel
    sha = file_sha256(ROOT / load_config("instruct")["split_file"])
    ok = runs[(runs.role == "final") & (runs.train_fraction == 1.0) & (runs.split_sha256 == sha)
              & runs.fold.isna()]
    ok = ok[[(Path(d) / "extra" / "adapter" / "adapter_model.safetensors").exists() for d in ok.dir]]
    ok = ok[~ok.run_id.str.contains("-rescored-")]
    return ok.sort_values("created").groupby("input").tail(1)


def rescore(old: pd.Series, df: pd.DataFrame) -> Path:
    import torch
    old_dir = Path(old["dir"])
    old_cfg = yaml.safe_load((old_dir / "config.yaml").read_text(encoding="utf-8"))
    cfg = load_config("instruct", {"input": old_cfg["input"], "train_fraction": 1.0,
                                   "run_role": old_cfg.get("run_role", "final")})
    a, b = flat(old_cfg), flat(cfg)
    diff = {k for k in set(a) | set(b) if a.get(k, "<missing>") != b.get(k, "<missing>")}
    if diff - ALLOWED_DIFF:
        raise RuntimeError(f"{old.run_id}: config differs from the current one in {sorted(diff - ALLOWED_DIFF)}; "
                           "rescoring would not match a fresh run")
    if not cfg.get("record_expected_rating"):
        raise RuntimeError("record_expected_rating is not on for instruct in configs/experiment.yaml")

    tok = M.load_tokenizer(cfg, padding_side="left")
    digit_ids = M.decimal_token_ids(tok)
    if not digit_ids:
        raise RuntimeError("digits / '.' are not single tokens; instruct(E) cannot be computed")
    model = M.load_causal_lm(cfg)
    model = M.add_lora(model, cfg["lora"], "CAUSAL_LM", cfg["model"]["quantization"] == "4bit",
                       cfg["gradient_checkpointing"])           # same wrapping as 06, then the saved weights
    M.restore_adapter(model, old_dir / "extra" / "adapter")
    model.eval()
    trainable, total = M.count_params(model)

    cost = CostTracker(cfg)
    dec = {**cfg["decoding"], "use_cache": True}
    parts = []
    for k in ("val", "test"):
        rows = df[df.split == k]
        kind = "per_problem" if k == "test" else "analysis"
        with cost.phase(f"infer_{k}", kind, n_items=len(rows)):
            g = M.generate_ratings(model, tok, rows, cfg, cfg["instruction"], 0.0, 1.0, dec,
                                   cfg["inference_batch_size"], expected_scale=None, cost=cost,
                                   phase=f"infer_{k}", expected_decimal=digit_ids)
        parts.append(g.assign(eval_split=k))
    preds = pd.concat(parts, ignore_index=True)
    preds["pred"] = preds["pred_parsed"]

    # agreement with the old greedy outputs
    old_p = pd.read_parquet(old_dir / "predictions.parquet")[["problem_id", "eval_split", "raw_output", "pred"]]
    m = preds.merge(old_p, on=["problem_id", "eval_split"], suffixes=("", "_old"), validate="one_to_one")
    same_text = (m.raw_output == m.raw_output_old).mean()
    print(f"  greedy text identical to the old run: {same_text:.4f} ({len(m)} items)")
    if same_text < 0.98:
        print("  WARNING: more than 2% of greedy outputs differ from the old run; check before using this run")
    print(f"  instruct(E): fallback rate {preds.expected_fallback.mean():.3f}, "
          f"mean digit mass {np.nanmean(preds.scale_mass):.3f}")

    # cost: old training + selection phases, new inference phases
    old_cost = json.loads((old_dir / "cost.json").read_text(encoding="utf-8"))
    for name, ph in old_cost.get("phases", {}).items():
        if not name.startswith("infer_"):
            cost.phases[name] = ph
    summ = cost.summary(trainable_params=trainable, total_params=total)
    summ["n_train"] = old_cost.get("n_train")
    summ["train_truncated"] = old_cost.get("train_truncated")
    summ["rescored_from"] = old["run_id"]

    old_meta = json.loads((old_dir / "meta.json").read_text(encoding="utf-8"))
    w = RunWriter(cfg, "instruct", tag="rescored")
    d = w.finalize(preds, summ, extra_meta={
        "best_epoch": old_meta.get("best_epoch"),
        "val_spearman_at_selection": old_meta.get("val_spearman_at_selection"),
        "model_revision_resolved": M.resolved_revision(model),
        "rescored_from": old["run_id"],
        "greedy_agreement_with_old": float(same_text),
        "note": "inference-only rescoring of the old run's best-epoch adapter to add pred_expected (instruct(E))"})
    del model; gc.collect(); torch.cuda.empty_cache()
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", help="old run ids (default: newest instruct/final/tf100 per input)")
    ap.add_argument("--dry-run", action="store_true", help="only show which runs would be rescored")
    args = ap.parse_args()
    sel = pick_runs(args.runs)
    if sel.empty:
        sys.exit("no instruct run with a saved adapter found")
    for _, r in sel.iterrows():
        print(f"{r.run_id}  (input={r.input}, best_epoch={r.get('best_epoch')}, adapter: "
              f"{(Path(r.dir) / 'extra' / 'adapter').exists()})")
    if args.dry_run:
        return
    df = load_split(load_config("instruct"))
    for _, r in sel.iterrows():
        print(f"\n== rescoring {r.run_id}")
        print("  wrote", rescore(r, df))
    print("\nDone. 07 now uses the rescored runs (newest per condition) and reports instruct(E).")


if __name__ == "__main__":
    main()
