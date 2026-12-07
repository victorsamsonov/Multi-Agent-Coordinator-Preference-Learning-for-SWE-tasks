import argparse
import shutil
import re
import subprocess
from pathlib import Path
from datasets import load_dataset, Dataset
import pathlib

SWE_BENCH_HF_PATH = "princeton-nlp/SWE-bench_Lite"
SEED = 42
class RepoLoaderHelper:
    def load_swe_bench_dataset(split="dev") -> Dataset:
        dataset = load_dataset(SWE_BENCH_HF_PATH, split=split)
        return dataset

# load sweb bench lite data (can determine if we use dev or test split)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("swebench-lite-repos"))
    parser.add_argument("--split", default="dev")
    parser.add_argument("--name", type=Path, required=True)
    args = parser.parse_args()

    if not shutil.which("git"):
        parser.exit(1, "Git is required")
    # split into dev or test metadata csv file
    loaded_swe_dataset = RepoLoaderHelper.load_swe_bench_dataset(split=args.split)
    if args.split == "dev":
        loaded_swe_dataset.to_csv(f"{args.output}/{args.name}.csv") 
    else:
        loaded_swe_dataset.to_csv(f"{args.output}/{args.name}.csv") 

if __name__ == "__main__":
    main()

