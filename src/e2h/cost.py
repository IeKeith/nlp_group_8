"""Consistent cost accounting across all estimators.

Units and definitions (the same for every condition):
* wall_s        elapsed wall-clock seconds of a phase (time.perf_counter, after torch.cuda.synchronize)
* gpu_hours     wall_s * n_gpus / 3600. A phase that holds 2 GPUs for 1 h costs 2 GPU-hours even if
                one GPU idles: we pay for what we reserve.
* peak_mem_gb   torch.cuda.max_memory_allocated summed over GPUs, in GiB (allocated, not reserved;
                nvidia-smi will show more because of the caching allocator)
* tokens_in     input tokens after the chat template and truncation, per problem
* tokens_out    generated tokens per problem (0 for probe / regression head)
* analysis      phases that are logged but excluded from every total (extra predictions made only
                for evaluation, e.g. prompting the dev set to score CV folds)
* phases        "one_off" phases (training, feature extraction on train/val, HP-search trials)
                vs "per_problem" phases (inference on the test set). Seconds per problem are
                measured at the fixed shared.inference_batch_size.
HP search: every trial is its own run with role=hp_search; 09_cost_benefit adds their GPU-hours to
the chosen configuration's one-off cost (Dodge et al., 2019).
"""
from __future__ import annotations

import contextlib
import platform
import time


def _cuda():
    try:
        import torch
        return torch if torch.cuda.is_available() else None
    except ImportError:
        return None


def gpu_info() -> dict:
    torch = _cuda()
    if torch is None:
        return {"gpu_name": "cpu", "n_gpus": 0}
    n = torch.cuda.device_count()
    return {"gpu_name": torch.cuda.get_device_name(0), "n_gpus": n,
            "cuda": torch.version.cuda, "torch": torch.__version__}


class CostTracker:
    def __init__(self, cfg: dict):
        self.info = gpu_info()
        self.info["host"] = platform.node()
        self.info["gpu_hour_usd"] = cfg.get("hardware", {}).get("gpu_hour_usd")
        self.info["inference_batch_size"] = cfg.get("inference_batch_size")
        self.phases: dict[str, dict] = {}
        self.extra: dict = {}

    @contextlib.contextmanager
    def phase(self, name: str, kind: str, n_items: int | None = None):
        """kind: 'one_off' (counted as training cost), 'per_problem' (test-set inference, the cost of
        rating new problems) or 'analysis' (recorded but NOT counted, e.g. prompting the dev items
        only so CV folds can be scored)."""
        assert kind in ("one_off", "per_problem", "analysis")
        torch = _cuda()
        if torch:
            torch.cuda.synchronize()
            for d in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(d)
        t0 = time.perf_counter()
        rec = {"kind": kind, "n_items": n_items}
        try:
            yield rec
        finally:
            if torch:
                torch.cuda.synchronize()
                rec["peak_mem_gb"] = sum(torch.cuda.max_memory_allocated(d)
                                         for d in range(torch.cuda.device_count())) / 2**30
            rec["wall_s"] = time.perf_counter() - t0
            ngpu = max(self.info.get("n_gpus", 0), 0)
            rec["gpu_hours"] = rec["wall_s"] * ngpu / 3600
            if n_items:
                rec["s_per_item"] = rec["wall_s"] / n_items
            # keep tokens added with add_tokens() while the phase was running
            self.phases[name] = {**self.phases.get(name, {}), **rec}

    def add_tokens(self, phase: str, tokens_in: int, tokens_out: int = 0):
        rec = self.phases.setdefault(phase, {})
        rec["tokens_in"] = rec.get("tokens_in", 0) + int(tokens_in)
        rec["tokens_out"] = rec.get("tokens_out", 0) + int(tokens_out)

    def summary(self, trainable_params: int | None = None, total_params: int | None = None) -> dict:
        one = [p for p in self.phases.values() if p.get("kind") == "one_off"]
        per = [p for p in self.phases.values() if p.get("kind") == "per_problem"]
        out = dict(self.info)
        out["phases"] = self.phases
        out["one_off_gpu_hours"] = sum(p.get("gpu_hours", 0) for p in one)
        out["per_problem_gpu_hours_total"] = sum(p.get("gpu_hours", 0) for p in per)
        out["total_gpu_hours"] = out["one_off_gpu_hours"] + out["per_problem_gpu_hours_total"]
        out["peak_mem_gb"] = max([p.get("peak_mem_gb", 0) or 0 for p in self.phases.values()] or [0])
        n_per = sum(p.get("n_items") or 0 for p in per)
        if n_per:
            out["infer_s_per_problem"] = sum(p["wall_s"] for p in per) / n_per
            out["tokens_in_per_problem"] = sum(p.get("tokens_in", 0) for p in per) / n_per
            out["tokens_out_per_problem"] = sum(p.get("tokens_out", 0) for p in per) / n_per
        out["trainable_params"] = trainable_params
        out["total_params"] = total_params
        out.update(self.extra)
        return out
