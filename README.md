# Prompt, Probe or Fine-Tune? Estimating problem difficulty on E2H-AMC

SUTD 50.040 NLP final project (group 8). We compare ways of getting a difficulty rating for a maths
competition problem out of one language model, **Qwen3.5-9B** (4-bit), on the **E2H-AMC** dataset
(3,975 AMC 8/10/12, AIME and HMMT problems with a difficulty rating each):

* **prompting**: ask the model for a rating (4 prompt styles)
* **linear probe**: read the rating off the model's hidden states
* **fine-tuning**: train a small regression head on top of the model (LoRA)
* **instruction tuning**: teach the model to write the rating as text (LoRA)
* **student agents**: let 10 copies of the model try to solve each problem; fewer correct = harder

Each method is run on the problem text alone (**P**) and on the problem plus its worked solution (**P+S**).
Everything is scored on the same 596 test problems.

## Where to start

Open the notebooks in `notebooks/` in number order. Each one already shows the output of its last run, so you
can read the results without running anything.

| notebook | what it does | where its output goes |
|---|---|---|
| `01_data_split_and_baselines` | downloads the data, makes the train/val/test split, scores 3 simple reference points (contest average, problem length, problem + solution length) | `data/`, `runs/reference-*` |
| `02_prompting` | asks the model for a rating with 4 prompt styles (`direct`, `cot_zero`, `cot_fewshot`, `cot_rubric`) × 2 inputs | `runs/prompting-*` |
| `03_extract_hidden_states` | saves the model's hidden states for every problem (input to the probe) | `features/problem/`, `features/problem_solution/` |
| `04_linear_probe` | fits the linear probe, picks the layer on val | `runs/probe-*` |
| `05a_finetune_regression_main` | LoRA fine-tune with a regression head, 100% of the training data, P and P+S | `runs/finetune-*` |
| `05b_finetune_regression_label_efficiency` | the same with 10%, 25% and 50% of the training data | `runs/finetune-*` |
| `06a_instruction_tune_main` | instruction tuning, 100% of the training data, P and P+S | `runs/instruct-*` |
| `06b_instruction_tune_label_efficiency` | the same with 10%, 25% and 50% of the training data | `runs/instruct-*` |
| `07a_agents` | student agents on the val and test problems (the 30% used by every method) | `runs/agents-*`, `results/agents_07_checks/` |
| `07b_agents_remaining70` | the same agents on the other 70% of problems, as an extra check | `runs_agents_train/` |
| `08_evaluate` | scores every run on the test set, with confidence intervals and paired tests | `results/eval_<date>_<hash>/` |
| `09_cost_benefit` | adds GPU cost to the scores: cost table, Pareto chart, label efficiency | `results/eval_<date>_<hash>/cost_benefit/` |

Notebooks 01–07 only **make** predictions. Notebooks 08 and 09 only **read** them, so all the numbers in the report
come from 08 and 09.

## Folder map

```
e2h_project/
├── README.md               this file
├── notebooks/              the 12 notebooks above (+ notebooks/README.md: detailed design notes)
├── configs/experiment.yaml every setting: model, training, prompts, evaluation, bootstrap
├── src/e2h/                shared Python code the notebooks import
│   ├── data.py, split.py       loading the data and the split
│   ├── modeling.py             loading Qwen, LoRA, training loops
│   ├── parsing.py              reading a rating out of generated text
│   ├── agents.py               student agents: grading and thresholds
│   ├── runs.py, cost.py        writing run folders and measuring GPU cost
│   ├── evaluation.py, metrics.py   choosing runs to score, Spearman, bootstrap, paired tests
│   └── config.py, paths.py, mock.py
├── data/
│   ├── raw/                the downloaded dataset
│   ├── processed/          e2h_amc.parquet: one clean table of all problems
│   └── splits/             split.parquet + split.json: the one split every notebook uses
├── features/               hidden states from 03 (about 4 GB; only 04 reads them)
├── runs/                   one folder per finished run (predictions + cost); 08 and 09 read these
├── runs_agents_train/      agents on the remaining 70% (07b_agents_remaining70)
├── results/                evaluation tables from 08 and 09, plus the 07a hand-check files
├── scripts/setup_cluster.sh    one-time setup of the Python environment on the GPU cluster
├── requirements.txt
└── finetune/               the Python environment (made by setup_cluster.sh; not part of the project)
```

## What is in a run folder

Every folder in `runs/` is one finished run, named
`<method>-<P|PS>-tf<training %>-s<seed>-<role>-<settings hash>-<date>-<time>`, for example
`probe-P-tf100-s1234-final-...`. It holds:

* `predictions.parquet`: one row per problem: the predicted rating, the split (`val`/`test`), and for
  generated answers the raw text and whether it could be read
* `meta.json`: what was run (method, input, strategy, training share, split checksum, status)
* `config.yaml`: the full settings used
* `cost.json`: GPU time, tokens, memory
* `extra/`: method-specific files (training history, LoRA adapter, per-layer probe results, agents' attempts)

In the name, `final` marks a main run and `cv-fold0` to `cv-fold4` mark the 5-fold cross-validation runs.
Runs are never edited; a redo is a new folder, and 08 always uses the newest complete run of each condition.

## Where the numbers are

After 08 and 09 run, the newest `results/eval_<date>_<hash>/` folder holds the following. (Until 08 is run
again, the only folder there, `eval_20261130-...`, is from an older evaluation that used an earlier prompt and
older instruction-tuning runs.)

| file | what it shows |
|---|---|
| `main_table_coprimary.csv` | the main table: overall ρ and within-contest ρ with 95% CIs for every condition |
| `metrics.csv` | every metric for every condition |
| `paired.csv` | the planned comparisons (P vs P+S, method vs method), Holm-adjusted |
| `prompt_strategies.csv`, `prompt_strategy_val.csv` | the 4 prompt styles compared with each other, and the val numbers used to pick the main one |
| `agents_paired.csv` | student agents vs the other methods |
| `label_efficiency.csv` | 10/25/50% training data vs prompting |
| `per_contest.csv`, `memorisation.csv`, `cv.csv`, `probe_layers.csv`, `parse_rates.csv` | extra checks |
| `cost_benefit/` | cost table, Pareto frontier, amortised cost, solution gain, total GPU-hours |

**Two scores are reported for everything.** *Overall ρ* is the Spearman rank correlation over all 596 test
problems. *Within-contest ρ* is the same correlation inside each contest (AMC 8, AMC 10, AMC 12, AIME,
HMMT-Nov, HMMT-Feb), averaged. Knowing only which contest a problem is from already gives overall ρ = 0.96 but
within-contest ρ = 0, so within-contest ρ is the better test of whether a method really sees difficulty.

**Condition names** in the tables: `probe/P` = probe on the problem only, `finetune/P+S` = fine-tune on problem +
solution, `@25%` = trained on 25% of the training data, `(E)` = expected rating (probability-weighted) instead of
the single generated number, `ref:` = reference point that uses no model. For prompting, `prompting/P` is the main
prompt style (`cot_fewshot`, chosen on the val set in `configs/experiment.yaml`,
`evaluation.prompting_main_strategy`); the other styles are `prompting[direct]/P`, `prompting[cot_zero]/P` and
`prompting[cot_rubric]/P`.

## Running it yourself

1. On the SUTD GPU cluster, open a JupyterLab terminal and run `bash scripts/setup_cluster.sh` once. It builds the
   `finetune` environment and the Jupyter kernel **Python (finetune)**. Use that kernel for every notebook.
2. The model (about 19 GB) downloads to the Hugging Face cache the first time a GPU notebook runs.
3. To redo the evaluation only, run `08_evaluate` and then `09_cost_benefit` (CPU, about 30 minutes in total).
   They read `runs/` and write a new `results/eval_*` folder; nothing else changes.
4. 02, 03, 05a, 05b, 06a, 06b, 07a and 07b need a GPU (24 GB) and take hours. Re-running one makes **new** run folders, and 08 will
   use those instead of the current ones. Do not re-run 01: it would rebuild the split, and every existing run
   would no longer match it.

## Good to know

* The split is a random 70/15/15 train/val/test split, stratified by contest. Every choice (layer, epoch, prompt
  style, agents' thresholds) was made on **val**; the test set was only used for the final scores.
* `07a_agents` writes its hand-check sheet and recalibrated thresholds to `logs/` in its code; those two files were
  moved to `results/agents_07_checks/`. Its `RESUME_FROM` setting names an unfinished agents run
  that was deleted after the finished run (`...-125702`) took over all its attempts; leave `RESUME_FROM` empty
  if you ever restart 07a.
* `03_extract_hidden_states` prints `features/v2/...` in its saved output. The features are now in
  `features/problem/` and `features/problem_solution/`, and the code writes there.
* `notebooks/README.md` has the full design notes (metrics, bootstrap, model choice). Parts of it describe older
  file names and scripts that are no longer in the project.
