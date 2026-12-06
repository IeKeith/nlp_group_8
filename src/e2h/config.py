"""One YAML config (configs/experiment.yaml) drives every notebook.

Each notebook does:
    cfg = load_config(method="finetune", overrides={...})
which returns the shared block merged with the method block and any overrides.
The *resolved* config is what gets hashed and saved next to the run outputs, so a
run folder always records exactly what produced it.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from .paths import CONFIGS

DEFAULT_CONFIG = CONFIGS / "experiment.yaml"


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(method: str | None = None, overrides: dict | None = None,
                path: Path | str = DEFAULT_CONFIG) -> dict:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = copy.deepcopy(raw["shared"])
    study_model = raw["shared"]["model"]["id"]
    if method is not None:
        if method not in raw["methods"]:
            raise KeyError(f"unknown method {method!r}; choose from {list(raw['methods'])}")
        cfg = deep_merge(cfg, raw["methods"][method])
        cfg["method"] = method
    cfg = deep_merge(cfg, overrides or {})
    _validate(cfg, study_model)
    return cfg


def load_eval_config(overrides: dict | None = None, path: Path | str = DEFAULT_CONFIG) -> dict:
    """The `evaluation` block (used by 08/09 only; it never affects runs or their hashes)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    ev = deep_merge(raw.get("evaluation", {}), overrides or {})
    prim = ev.get("primary_metrics", [])
    if not prim or not set(prim) <= set(ev.get("metrics", [])):
        raise ValueError("evaluation.primary_metrics must be non-empty and listed in evaluation.metrics")
    return ev


def _validate(cfg: dict, study_model: str) -> None:
    m = cfg.get("model", {})
    if m.get("id") != study_model and not cfg.get("allow_other_model_for_debug", False):
        # The study design fixes ONE backbone (shared.model.id) for every estimator.
        raise ValueError(
            f"model.id is {m.get('id')!r}; every estimator must use the study backbone {study_model!r} "
            "(shared.model.id). Set allow_other_model_for_debug: true ONLY for smoke tests.")
    if m.get("quantization") not in ("none", "4bit"):
        raise ValueError("model.quantization must be 'none' or '4bit' (and the same for every method)")
    if cfg.get("input") not in (None, "problem", "problem_solution"):
        raise ValueError("input must be 'problem' or 'problem_solution'")
    tf = cfg.get("train_fraction", 1.0)
    if tf not in (0.10, 0.25, 0.50, 1.0):
        raise ValueError("train_fraction must be one of 0.10, 0.25, 0.50, 1.0 (nested subsets in the split file)")


def config_hash(cfg: dict) -> str:
    """Hash of the resolved config, ignoring keys that do not change results."""
    ignore = {"output_root", "notes", "run_role"}
    clean = {k: v for k, v in cfg.items() if k not in ignore}
    blob = json.dumps(clean, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def dump_yaml(cfg: dict, path: Path) -> None:
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def as_flat(cfg: dict, prefix: str = "") -> dict[str, Any]:
    out = {}
    for k, v in cfg.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(as_flat(v, key + "."))
        else:
            out[key] = v
    return out
