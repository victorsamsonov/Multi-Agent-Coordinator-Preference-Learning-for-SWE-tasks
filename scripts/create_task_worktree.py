import argparse
import shutil
import re
import subprocess
from pathlib import Path
from datasets import load_dataset, Dataset
import pandas as pd
from constants import METADATA_COLUMNS, PROCESS_FIRST, PATH_REPOS
from git import Repo

def setup_helper(metadata_row):
    return

repo_col_process = lambda x: x.split("/")[-1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata_path", type=Path, default="swebench-lite-repos/dev_metadata.csv")
    parser.add_argument("--task_row_id", type=int, default=PROCESS_FIRST)
    args = parser.parse_args()

    if not shutil.which("git"):
        parser.exit(1, "Git is required")

    task_row_id = args.task_row_id
    metadata_df = pd.read_csv(args.metadata_path)
    metadata_row = metadata_df.iloc[task_row_id, :]
    (repo, 
     instance_id, 
     base_commit, 
     patch, 
     test_patch, 
     problem_statement, 
     hints_text, 
     created_at, 
     version, 
     FAIL_TO_PASS, 
     PASS_TO_PASS, 
     environment_setup_commit) = metadata_row[METADATA_COLUMNS]
    repo_name = repo_col_process(repo)
    
    source_path = f"./{PATH_REPOS}/{repo_name}/{repo_name}"
    worktree_path = Path(PATH_REPOS) / "worktrees" / instance_id

    repo = Repo(source_path) # repo object
    repo.commit(base_commit) # go to right commit
    worktree_path.parent.mkdir(parents=True, exist_ok=True)

    if worktree_path.exists():
        raise FileExistsError(worktree_path)

    repo.git.worktree(
        "add",
        "--detach",
        str(worktree_path.resolve()),
        base_commit
    ) # add worktree with relevant base commit

    task_repo = Repo(worktree_path)
    task_repo.git.switch("-c", f"swebench/{instance_id}") # create a branch in worktree for the issue
    return worktree_path

if __name__ == "__main__":
    main()

