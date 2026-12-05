# Notebooks: Prompt, Probe or Fine-Tune? (E2H-AMC, Qwen3.5-9B)

One backbone (`Qwen/Qwen3.5-9B`, 4-bit NF4 for every estimator), one dataset (E2H-AMC, 3,975 problems), one split file, and
8 conditions: {prompting, linear probe, regression-head fine-tune, instruction tune} × {problem,
problem + solution}.

| # | notebook | runs on | reads | writes (write-once) |
|---|---|---|---|---|
| 01 | `01_data_split_and_baselines` | CPU, 1 min | HF `furonghuang-lab/Easy2Hard-Bench` / `E2H-AMC` | `data/processed/e2h_amc.parquet`, `data/splits/split.*`, `runs/reference-*` (contest-mean and length references; no model) |
| 02 | `02_prompting` | 1 GPU ≥ 20 GB | split | `runs/prompting-*` (raw text, parsed 1–9 rating, expected rating) |
| 03 | `03_extract_hidden_states` | 1 GPU ≥ 20 GB | split | `features/<input>/{last,mean}.npy` (33 layers × 4,096, ≈4.3 GB total) |
| 04 | `04_linear_probe` | CPU (GPU faster) | features | `runs/probe-*` (+ per-layer predictions) |
| 05 | `05_finetune_regression` | 1 GPU ≥ 20 GB | split | `runs/finetune-*` (+ LoRA adapter) |
| 06 | `06_instruction_tune` | 1 GPU ≥ 20 GB | split | `runs/instruct-*` (raw text, parsed 0–1 rating, digit-weighted expected rating; + LoRA adapter) |
| 07 | `07_evaluate` | CPU, minutes | `runs/` only | `results/eval_<time>_<hash>/` |
| 08 | `08_cost_benefit` | CPU | `runs/` + latest `results/eval_*` | `results/eval_*/cost_benefit/` |
| 09 | `09_agents` | 1 GPU ≥ 20 GB, **~5–11 h** (estimate) | split | `runs/agents-*` (N blind solver attempts per test problem, judge verdicts, difficulty scores) |

**Extra estimator: agents (09, blind solve, then judge).** N = 8 sampled attempts per test problem
from the same backbone see the **problem only**. A judge (rules, then the backbone as a YES/NO judge for
the pairs the rules cannot settle) compares each final answer with the dataset's `answer`. The
prediction is the smoothed log-odds of failure, log((N − k + 0.5)/(k + 0.5)) with k correct attempts.
The variants are `agents(fail)` (1 − k/N), `agents(combo)` (failure rate, ties broken by disagreement
and then tokens) and `agents(agree)` (answer disagreement only, which needs no answer key). It is
zero-shot, with 0 trainable parameters, test-only and no CV. In the label-efficiency plot it is a flat band.
* It is **one** condition, `agents/P`. Showing the solution to the solvers would give the answer away.
  The judge uses the answer key, which no other `/P` condition sees, so say this in the paper.
* It is not in the joint co-primary Holm family. 07 (section 6b) tests it against
  `evaluation.agents_baselines` in its own exploratory family (`agents_paired.csv`), so it changes no
  existing p-value.
* `extra/attempts.parquet` keeps every attempt (raw text, extracted answer, rule and LLM verdicts).
  Section 5 of 09 re-scores a finished run on CPU into a new run that inherits its cost.
* Run the smoke test first (`SMOKE = True`). Then run it headless, like 05/06:
  `nohup jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=finetune notebooks/09_agents.ipynb > logs_09.txt 2>&1 &`.
  If it is killed, set `RESUME_FROM` to the unfinished run folder. Finished problems and their GPU
  time are carried over.

**Two co-primary metrics.** Results are reported on both:
* **overall ρ**: Spearman over all 596 test problems, the proposal's metric.
* **within-contest ρ**: Spearman inside each of the 6 contests, combined weighted by the number of
  test problems per contest. The unweighted mean and each contest's ρ are reported next to it.

Both are needed because contest identity alone (`ref:contest_mean`) already gives overall
ρ = 0.96 [0.94, 0.97] but within-contest ρ = 0, so overall ρ mostly rewards recognising the
contest. Within-contest ρ measures the difficulty signal itself. For P+S estimators the bar is
`ref:length_problem_solution`, which reaches within-contest ρ = 0.50.

Each metric gets percentile and BCa CIs from the paper-within-contest bootstrap. The paired
tests for both metrics share one Holm family: 18 planned contrasts × 2 = 36 tests (the 4 methods'
solution effects, the solution effects of the variants `prompting(E)` and `instruct(E)`, and 12
method pairs). 08 draws the
Pareto frontier and label-efficiency curves on within-contest ρ, with overall ρ as the second
panel. All of these settings live in the `evaluation` block of `configs/experiment.yaml`.

**Rules that keep results honest**
* Every notebook reads `data/splits/split.parquet`: a random 70/15/15 train/val/test split,
  stratified by contest, of the data as released (no deduplication), with 5 CV folds over train + val
  and nested label-efficiency subsets (10/25/50/100% of train). Every run records the split's SHA-256,
  and 07 ignores runs made with a different split.
* Generation, extraction and training happen only in 02–06 and 09. Each run is a new folder under `runs/`:
  `config.yaml` (the resolved config), `meta.json`, `predictions.parquet` and `cost.json`, made
  read-only once finished. To redo something, make a new run. Never edit an old one.
* 07 and 08 only read. Change metrics, bootstrap settings or the unparseable policy in the
  `evaluation` block of `configs/experiment.yaml`, or per run in 07's `EVAL_OVERRIDES`, then
  re-run. The saved predictions stay fixed.
* All hyperparameters live in `configs/experiment.yaml` (`shared` + `methods.<name>`). Per-run
  tweaks go in each notebook's `OVERRIDES` cell. `config.py` refuses any model other than
  the study backbone (`shared.model.id`) unless `allow_other_model_for_debug` is set, which is for
  smoke tests only.

**Smoke testing without the real model.** Set `SMOKE = True` and `SMOKE_MODEL` to a tiny checkpoint
with the same architecture (`tiny-random/qwen3.8`, 18 MB), and override
`"model": {"quantization": "none", "dtype": "float32"}` on CPU. Use `OVERRIDES = {"output_root": "runs_test", ...}` so smoke runs never mix with real
ones; smoke runs also get `run_role: smoke`, which 07 excludes.

**Testing evaluation before any GPU run.** In 07 set `RUNS_DIR_NAME = "runs_mock"`,
`INCLUDE_MOCK = True` and `MAKE_MOCK = True`. In 08 set `INCLUDE_MOCK = True`. This writes synthetic predictions to `runs_mock/`, and results get a `_MOCK`
suffix.

**Backbone and hardware.** The GPU budget is one 24 GB slice (MIG) of an RTX PRO 6000 Blackwell.
The only Qwen3.8 checkpoints are 27B and 2.4T-A95B. Qwen3.8-27B needs ~54 GB in bf16 and 16–19 GB
just to run in 4-bit, so LoRA training does not reliably fit. The study therefore uses
**Qwen/Qwen3.5-9B**: the largest official Qwen model that fits all four methods. It has the same
hybrid architecture (3 Gated DeltaNet blocks + 1 gated attention block, repeated), the same tokenizer
and chat template as Qwen3.8, 32 layers and hidden size 4,096. Every estimator uses it in **4-bit NF4**
(bf16 compute; embeddings and output layers in bf16), so precision is not confounded with method.
The checkpoint is a vision-language model; only the text model is used.

**Running on the SUTD GPU cluster (JupyterHub).** The GPU is a shared cluster slice, not a local
card: a 24 GB MIG partition of an RTX PRO 6000 Blackwell, reached through the group's JupyterLab
server. Things to check once, from a JupyterLab **Terminal** on the cluster:
1. Copy the project to the server (upload `e2h_project.zip`, then
   `unzip e2h_project.zip`, or `python -m zipfile -e e2h_project.zip .` if unzip is missing).
   Paths are relative to the project root, so nothing needs editing.
2. `cd e2h_project && bash scripts/setup_cluster.sh` creates the venv `finetune` (reusing the
   cluster's torch 2.11.0+cu128, which supports Blackwell), installs `requirements.txt`, registers
   the Jupyter kernel **Python (finetune)** and checks 4-bit on the GPU. Pick that kernel for every
   notebook; in a terminal run `source finetune/bin/activate` first.
3. Disk: the Qwen3.5-9B weights are ~19 GB (Qwen3.8-27B ~55 GB). Check your quota with `df -h ~`
   and, if home is small, point the Hugging Face cache at a larger volume:
   `export HF_HOME=/path/with/space/hf_cache` (also put it in `~/.bashrc`).
4. Long runs (05/06 train for hours) should not depend on the browser tab staying open. Run them
   headless from the terminal so an idle-culled or closed browser session does not kill them, e.g.
   `nohup jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=finetune notebooks/05_finetune_regression.ipynb > logs_05.txt 2>&1 &`
   Each run is written to `runs/` only when it finishes, so a killed session loses only the run in progress.
5. The group server may be shared with teammates: two people training at once on one 24 GB slice
   will run out of memory. Agree who runs what.

**Before the first GPU run**, check memory on the cluster GPU (about 10 minutes, from the terminal):

```
python scripts/gpu_memory_check.py
```

It runs one worst-case step of each GPU notebook (the longest problem + solution inputs at
max_length) and prints the peak memory of each. To test whether the 27B model would fit instead:
`python scripts/gpu_memory_check.py --model Qwen/Qwen3.8-27B --n-layers 64 --hidden 5120`.
If every step is OK, you can switch `shared.model` to it (id, n_layers, hidden_size) for ALL methods.

**Environment for the GPU notebooks.** See `requirements.txt`. Qwen3.5 needs transformers 5.x.
The GPU code was smoke-tested on CPU with `tiny-random/qwen3.8` (same architecture) using torch
2.15.0, transformers 5.23.0, peft 0.21.3. Install `flash-linear-attention` and `causal-conv1d` for
fast Gated DeltaNet kernels; without them transformers uses a correct but slow PyTorch fallback.
