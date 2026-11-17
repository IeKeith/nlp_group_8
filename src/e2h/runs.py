"""Write-once run folders.

runs/<run_id>/
    config.yaml         resolved config (exactly what produced the run)
    meta.json           run id, method, input, condition, model id + revision, config hash, seed,
                        train_fraction, role, fold, split file + sha256, status, timestamps
    predictions.parquet one row per (problem_id, eval_split): pred, plus raw text / parse flag /
                        tokens / latency for generative methods
    cost.json           GPU-hours, wall-clock, peak memory, trainable params, tokens (see cost.py)
    extra/              anything else (per-layer probe scores, training curves, adapter path...)

Files are made read-only once written and `finalize()` refuses to overwrite an existing run, so
evaluation can never silently read something that was regenerated. To redo a run, make a NEW run
(new timestamp => new run id); old runs stay for the record and can be excluded by run id.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import stat
from pathlib import Path

import pandas as pd

from .config import config_hash, dump_yaml
from .data import file_sha256
from .paths import ROOT, RUNS

METHODS = ("prompting", "probe", "finetune", "instruct", "reference")
PRED_REQUIRED = ["problem_id", "eval_split", "pred"]


def condition_name(method: str, input_: str) -> str:
    return f"{method}/{'P' if input_ == 'problem' else 'P+S'}"


class RunWriter:
    def __init__(self, cfg: dict, method: str, runs_root: Path | str | None = None,
                 fold: int | None = None, tag: str = ""):
        assert method in METHODS, method
        self.cfg, self.method, self.fold = cfg, method, fold
        self.chash = config_hash(cfg)
        ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        tf = int(round(cfg.get("train_fraction", 1.0) * 100))
        inp = "P" if cfg.get("input") == "problem" else "PS"
        parts = [method, inp, f"tf{tf}", f"s{cfg.get('seed')}", cfg.get("run_role", "final")]
        if fold is not None:
            parts.append(f"fold{fold}")
        if tag:
            parts.append(tag)
        self.run_id = "-".join(parts + [self.chash, ts])
        root = Path(runs_root) if runs_root else (ROOT / cfg.get("output_root", "runs"))
        self.dir = root / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        (self.dir / "extra").mkdir()
        split_path = ROOT / cfg["split_file"]
        self.meta = {
            "run_id": self.run_id, "method": method, "input": cfg.get("input"),
            "condition": condition_name(method, cfg.get("input")),
            "model_id": cfg["model"]["id"], "model_revision": cfg["model"].get("revision"),
            "config_hash": self.chash, "seed": cfg.get("seed"),
            "train_fraction": cfg.get("train_fraction", 1.0), "role": cfg.get("run_role", "final"),
            "fold": fold, "split_file": cfg["split_file"], "split_version": cfg.get("split_version"),
            "split_sha256": file_sha256(split_path) if split_path.exists() else None,
            "created": dt.datetime.now().isoformat(timespec="seconds"), "status": "running",
        }
        dump_yaml(cfg, self.dir / "config.yaml")
        self._write_json("meta.json", self.meta)

    def _write_json(self, name, obj):
        with open(self.dir / name, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=str)

    def set_meta(self, **kw):
        self.meta.update(kw)
        self._write_json("meta.json", self.meta)

    def finalize(self, predictions: pd.DataFrame, cost: dict, extra_meta: dict | None = None):
        missing = [c for c in PRED_REQUIRED if c not in predictions.columns]
        if missing:
            raise ValueError(f"predictions missing columns {missing}")
        if predictions.duplicated(["problem_id", "eval_split"]).any():
            raise ValueError("duplicate (problem_id, eval_split) rows")
        if (self.dir / "predictions.parquet").exists():
            raise FileExistsError("run already finalized; create a new run instead")
        predictions = predictions.copy()
        for k in ("run_id", "method", "input", "config_hash", "seed", "train_fraction", "fold", "role"):
            predictions[k] = self.meta[k]
        predictions.to_parquet(self.dir / "predictions.parquet", index=False)
        self._write_json("cost.json", cost)
        self.meta.update(extra_meta or {})
        self.meta.update(status="complete", finished=dt.datetime.now().isoformat(timespec="seconds"),
                         n_predictions=int(len(predictions)))
        self._write_json("meta.json", self.meta)
        for p in self.dir.rglob("*"):
            if p.is_file():
                os.chmod(p, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
        return self.dir


def list_runs(runs_root: Path | str | None = None, status: str = "complete") -> pd.DataFrame:
    root = Path(runs_root) if runs_root else RUNS
    rows = []
    for m in sorted(root.glob("*/meta.json")):
        meta = json.loads(m.read_text(encoding="utf-8"))
        if status and meta.get("status") != status:
            continue
        cost_p = m.parent / "cost.json"
        if cost_p.exists():
            meta.update({f"cost.{k}": v for k, v in json.loads(cost_p.read_text()).items()
                         if not isinstance(v, (dict, list))})
        meta["dir"] = str(m.parent)
        rows.append(meta)
    return pd.DataFrame(rows)


def load_predictions(run_dirs) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(Path(d) / "predictions.parquet") for d in run_dirs], ignore_index=True)
