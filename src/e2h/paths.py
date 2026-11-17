"""Project paths. Everything is resolved relative to the project root so notebooks
can be run from `notebooks/` or from the root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"
FEATURES = ROOT / "features"          # hidden states for probing (large, not versioned in git)
RUNS = ROOT / "runs"                  # immutable prediction + cost outputs, one folder per run
RESULTS = ROOT / "results"            # evaluation tables / figures (re-creatable from RUNS)
CONFIGS = ROOT / "configs"

HF_DATASET = "furonghuang-lab/Easy2Hard-Bench"
HF_SUBSET = "E2H-AMC"

for _p in (DATA_RAW, DATA_PROCESSED, SPLITS, FEATURES, RUNS, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)
