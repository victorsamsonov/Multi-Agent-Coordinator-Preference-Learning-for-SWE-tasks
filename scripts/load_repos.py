import argparse
import shutil
import re
import subprocess
from pathlib import Path
from datasets import load_dataset
import pathlib


SWE_BENCH_HF_PATH = "princeton-nlp/SWE-bench_Lite"
SEED = 42
class RepoLoaderHelper:
    def load_swe_bench_dataset(split="dev"):
        dataset = load_dataset(SWE_BENCH_HF_PATH, split=split)
        return dataset

# load sweb bench lite data (can determine if we use dev or test split)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("swebench-lite-repos"))
    parser.add_argument("--split", type=Path, default=Path("dev"))
    args = parser.parse_args()

    if not shutil.which("git"):
        parser.exit(1, "Git is required")
    
    loaded_swe_dataset = RepoLoaderHelper.load_swe_bench_dataset(split=args.split)
    repos = set(loaded_swe_dataset["repo"])
    for repo in repos:
        new_folder = args.output / repo
        github_url = f"https://github.com/{repo}.git"
        if not new_folder.exists():
            print(new_folder)
            new_folder.mkdir(parents=True, exist_ok=True)
            if subprocess.run(["git", "clone", "--", github_url, str(new_folder)]).returncode:
                print(f"repo: {repo} failed")

if __name__ == "__main__":
    main()

