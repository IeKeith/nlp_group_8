"""Loading E2H-AMC and building model inputs.

Facts checked in notebooks/01_data_split_and_baselines.ipynb (HF snapshot downloaded 2026-11-16):
* 3,975 problems = HF 'train' (1,000) + HF 'eval' (2,975). We pool both and make our own split.
* tags: AMC8 461, AMC10 904, AMC12 583, AIME 284, HMMT-Nov 781, HMMT-Feb 962 (matches the proposal).
* `rating` in [0, 1], 0 = easiest, 1 = hardest (min-max scaled `unnorm_rating`); within a
  contest it is a monotone decreasing function of `item_difficulty` (% of contestants correct).
* `ever_exist` = "whether the problem exists in the MATH dataset" (dataset card). We keep it as
  `in_math`, a memorisation / contamination flag.
* every problem has a non-empty `solution`; AMC problems are stored WITHOUT their answer choices.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .paths import DATA_PROCESSED, DATA_RAW, HF_DATASET, HF_SUBSET, ROOT

PROCESSED_FILE = DATA_PROCESSED / "e2h_amc.parquet"
TAG_ORDER = ["AMC8", "AMC10", "AMC12", "AIME", "HMMT-Nov", "HMMT-Feb"]
EXPECTED_COUNTS = {"AMC8": 461, "AMC10": 904, "AMC12": 583, "AIME": 284, "HMMT-Nov": 781, "HMMT-Feb": 962}


def download_raw(force: bool = False) -> list[Path]:
    """Fetch the two official parquet files of the E2H-AMC subset from the Hugging Face Hub."""
    from huggingface_hub import hf_hub_download

    paths = []
    for split in ("train", "eval"):
        fn = f"{HF_SUBSET}/{split}-00000-of-00001.parquet"
        local = DATA_RAW / fn
        if force or not local.exists():
            hf_hub_download(HF_DATASET, fn, repo_type="dataset", local_dir=str(DATA_RAW))
        paths.append(local)
    if force or not (DATA_RAW / "README.md").exists():
        hf_hub_download(HF_DATASET, "README.md", repo_type="dataset", local_dir=str(DATA_RAW))
    return paths


def load_raw() -> pd.DataFrame:
    tr = pd.read_parquet(DATA_RAW / HF_SUBSET / "train-00000-of-00001.parquet")
    ev = pd.read_parquet(DATA_RAW / HF_SUBSET / "eval-00000-of-00001.parquet")
    return pd.concat([tr.assign(hf_split="train"), ev.assign(hf_split="eval")], ignore_index=True)


def make_problem_id(r) -> str:
    month = "" if r["month"] in ("N/A", None) else f"-{r['month']}"
    return f"{r['tag']}-{r['year']}{month}-{r['subtest']}-{int(r['index']):02d}"


def build_processed(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["problem_id"] = df.apply(make_problem_id, axis=1)
    df["paper_id"] = df["tag"] + "|" + df["year"].astype(str) + "|" + df["month"].astype(str) + "|" + df["subtest"].astype(str)
    df["in_math"] = df["ever_exist"].astype(bool)
    df["n_chars_problem"] = df["problem"].str.len()
    df["n_chars_solution"] = df["solution"].str.len()
    keep = ["problem_id", "tag", "contest", "subtest", "year", "month", "index", "paper_id",
            "problem", "solution", "answer", "rating", "rating_std", "rating_quantile",
            "unnorm_rating", "item_difficulty", "rating_tag", "test_tag", "in_math", "hf_split",
            "n_chars_problem", "n_chars_solution"]
    df = df[keep]
    df["tag"] = pd.Categorical(df["tag"], categories=TAG_ORDER, ordered=True)
    return df.sort_values(["tag", "year", "month", "subtest", "index"]).reset_index(drop=True)


def load_processed() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED_FILE)
    df["tag"] = pd.Categorical(df["tag"].astype(str), categories=TAG_ORDER, ordered=True)
    return df


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(cfg: dict) -> pd.DataFrame:
    """Processed problems joined with the shared split file (the ONLY split any notebook uses)."""
    split = pd.read_parquet(ROOT / cfg["split_file"])
    df = load_processed().merge(split, on="problem_id", how="inner", validate="one_to_one")
    assert len(df) == len(split) == 3975, "split file and data disagree"
    return df


def training_ids(df: pd.DataFrame, train_fraction: float) -> pd.Series:
    """Rows used for training under the main protocol at a given label budget (nested subsets)."""
    col = {1.0: "in_train_100", 0.5: "in_train_50", 0.25: "in_train_25", 0.10: "in_train_10"}[train_fraction]
    return df.loc[df[col], "problem_id"]


def build_user_text(row, cfg: dict, instruction: str | None = None) -> str:
    """The text the model sees (without the chat template). Identical across methods for a given input."""
    p = cfg["prompt"]
    body = (p["problem_solution"] if cfg["input"] == "problem_solution" else p["problem_only"]).format(
        problem=row["problem"].strip(), solution=row["solution"].strip())
    if cfg.get("include_contest_in_input"):
        body = f"Contest: {row['tag']} {row['year']}\n\n" + body
    if instruction:
        body = body + "\n\n" + instruction
    return body


def build_chat(row, cfg: dict, instruction: str | None = None) -> list[dict]:
    return [{"role": "system", "content": cfg["prompt"]["system"]},
            {"role": "user", "content": build_user_text(row, cfg, instruction)}]
