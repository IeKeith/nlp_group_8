"""Run the notebooks one after another, unattended (e.g. overnight), on ONE GPU.

Start it from a JupyterLab terminal so it keeps running after the browser closes:

    cd ~/e2h_project && source finetune/bin/activate
    nohup python scripts/overnight.py > logs/overnight_nohup.txt 2>&1 &
    tail -f logs/overnight_latest/log.txt        # watch progress; Ctrl+C stops watching, not the run

Why one at a time: every GPU notebook loads the 9B model (6 GiB) and training peaks at ~17 GiB of
the 24 GB slice, so two GPU notebooks at once would run out of memory.

What it does
* Runs each step in the plan below in a fresh kernel (GPU memory is fully freed between steps).
* Changes only the flags in each notebook's CONFIG cell (e.g. RUN_LABEL_EFFICIENCY = False), never
  the original files: the executed copy, with all outputs, is saved in logs/overnight_<time>/.
* If a step fails it logs the error and moves on to the next step.
* --stop-at 08:30 starts no new step after that time (a running step is not interrupted).

Order = most important first, so a short night still yields the main comparison:
  01 data checks, split, reference baselines (CPU, minutes; also checks the environment)
  02 prompting, 03 hidden states, 04 linear probe
  05 regression fine-tune, main runs only    06 instruction tuning, main runs only
  07 evaluation (interim results)
  05 / 06 label-efficiency runs (10/25/50% of train)
  07 evaluation again, 08 cost-benefit
Label-efficiency runs started separately train the configured num_epochs (they cannot see the main
run's selected epoch, which only exists inside the other kernel).

Other options:  --only 02 03   run just these steps (by notebook number)
                --dry-run      print the plan and exit
                --test         run 07 on mock predictions (checks this script, no GPU, writes *_MOCK)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

# (notebook number, notebook file, flags to set in its CONFIG cell, label)
PLAN = [
    ("01", "01_data_split_and_baselines.ipynb", {}, "data, split, reference baselines"),
    ("02", "02_prompting.ipynb", {"SMOKE": False}, "prompting"),
    ("03", "03_extract_hidden_states.ipynb", {"SMOKE": False}, "hidden states"),
    ("04", "04_linear_probe.ipynb", {"SMOKE": False}, "linear probe"),
    ("05", "05_finetune_regression.ipynb",
     {"SMOKE": False, "RUN_MAIN": True, "RUN_LABEL_EFFICIENCY": False}, "fine-tune: main"),
    ("06", "06_instruction_tune.ipynb",
     {"SMOKE": False, "RUN_MAIN": True, "RUN_LABEL_EFFICIENCY": False}, "instruct: main"),
    ("07", "07_evaluate.ipynb", {}, "evaluation (interim)"),
    ("05", "05_finetune_regression.ipynb",
     {"SMOKE": False, "RUN_MAIN": False, "RUN_LABEL_EFFICIENCY": True}, "fine-tune: label efficiency"),
    ("06", "06_instruction_tune.ipynb",
     {"SMOKE": False, "RUN_MAIN": False, "RUN_LABEL_EFFICIENCY": True}, "instruct: label efficiency"),
    ("07", "07_evaluate.ipynb", {}, "evaluation (final)"),
    ("08", "08_cost_benefit.ipynb", {}, "cost-benefit"),
]
TEST_PLAN = [("07", "07_evaluate.ipynb",
              {"RUNS_DIR_NAME": "runs_mock", "INCLUDE_MOCK": True, "MAKE_MOCK": True}, "evaluation on mock data (test)")]


def set_flags(nb, flags: dict) -> None:
    """Replace `NAME = ...` (first occurrence, start of line) in the notebook's code cells."""
    for name, value in flags.items():
        pat = re.compile(rf"^{re.escape(name)}\s*=.*?(?=\s*#|$)", re.M)
        for cell in nb.cells:
            if cell.cell_type == "code" and pat.search(cell.source):
                cell.source = pat.sub(f"{name} = {value!r}", cell.source, count=1)
                break
        else:
            raise KeyError(f"flag {name} not found in the notebook")


def make_kernel(run_dir: Path) -> str:
    """A kernel spec that uses THIS python (the finetune venv), independent of ~/.local permissions."""
    kdir = run_dir / "jupyter" / "kernels" / "e2h-overnight"
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "e2h overnight", "language": "python"}))
    os.environ["JUPYTER_PATH"] = str(run_dir / "jupyter") + os.pathsep + os.environ.get("JUPYTER_PATH", "")
    return "e2h-overnight"


def gpu_line() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return f"{torch.cuda.get_device_name(0)} | free {free / 2**30:.1f} / {total / 2**30:.1f} GiB"
        return "no CUDA GPU visible"
    except Exception as e:  # noqa: BLE001
        return f"torch check failed: {type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", help="notebook numbers to run, e.g. 02 03")
    ap.add_argument("--stop-at", help="HH:MM local time; start no new step after it")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()

    plan = TEST_PLAN if a.test else PLAN
    if a.only:
        plan = [p for p in plan if p[0] in a.only]
    stop_at = None
    if a.stop_at:
        h, m = map(int, a.stop_at.split(":"))
        now = dt.datetime.now()
        stop_at = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if stop_at <= now:
            stop_at += dt.timedelta(days=1)

    if a.dry_run:
        for i, (num, f, flags, label) in enumerate(plan, 1):
            print(f"{i:2d}. {f:34s} {label:30s} {flags}")
        print("stop-at:", stop_at or "none")
        return

    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
    run_dir = ROOT / "logs" / f"overnight_{stamp}{'_test' if a.test else ''}"
    run_dir.mkdir(parents=True, exist_ok=True)
    latest = ROOT / "logs" / "overnight_latest"
    try:
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(run_dir, target_is_directory=True)
    except OSError:
        pass  # e.g. Windows without symlink rights; the dated folder is still there
    log_f = open(run_dir / "log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n"); log_f.flush()

    kernel = make_kernel(run_dir)
    log(f"python {sys.executable}")
    log(f"GPU: {gpu_line()}")
    log(f"{len(plan)} steps; stop-at {stop_at or 'none'}; outputs in {run_dir}")
    summary = []
    t_all = time.time()
    for i, (num, fname, flags, label) in enumerate(plan, 1):
        if stop_at and dt.datetime.now() >= stop_at:
            log(f"stop-at reached; not starting step {i} ({label}) or later")
            summary += [(i, label, "NOT STARTED", 0.0) for i, (_, _, _, label) in
                        list(enumerate(plan, 1))[i - 1:]]
            break
        suffix = "_" + re.sub(r"\W+", "_", label.split(":")[-1].strip()) if ":" in label else ""
        out = run_dir / f"{i:02d}_{Path(fname).stem}{suffix}.ipynb"
        log(f"START {i}/{len(plan)}  {fname}  ({label})  flags={flags}")
        t0 = time.time()
        status = "OK"
        nb = nbformat.read(NB_DIR / fname, as_version=4)
        try:
            set_flags(nb, flags)
            NotebookClient(nb, timeout=None, kernel_name=kernel, allow_errors=False,
                           resources={"metadata": {"path": str(NB_DIR)}}).execute()
        except CellExecutionError as e:
            status = "FAILED"
            msg = re.sub(r"\[[0-9;]*m", "", str(e)).strip().splitlines()
            log("  error (last lines):\n    " + "\n    ".join(msg[-8:]))
        except Exception as e:  # noqa: BLE001  (kernel died, OOM kill, bad flag, ...)
            status = "FAILED"
            log("  error: " + "".join(traceback.format_exception_only(type(e), e)).strip())
        finally:
            nbformat.write(nb, out)
        mins = (time.time() - t0) / 60
        log(f"{'END  ' if status == 'OK' else 'FAIL '} {i}/{len(plan)}  {label}  {mins:.1f} min  -> {out.name}")
        summary.append((i, label, status, mins))

    log(f"ALL DONE in {(time.time() - t_all) / 3600:.2f} h")
    log("SUMMARY\n" + "\n".join(f"  {i:2d}. {label:32s} {st:12s} {m:7.1f} min" for i, label, st, m in summary))
    log_f.close()


if __name__ == "__main__":
    main()
