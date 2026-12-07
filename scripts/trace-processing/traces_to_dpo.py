#!/usr/bin/env python3
"""Convert collected runs into candidates, scores, and DPO pairs."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def run(script, *arguments):
    command = [
        sys.executable,
        str(ROOT / script),
        *map(str, arguments),
    ]
    print("\nRunning:", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def has_decisions(run_directory):
    """Ignore runs that failed before recording coordinator decisions."""
    for path in (run_directory / "traces").rglob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue

        if (
            isinstance(record, dict)
            and "step" in record
            and isinstance(record.get("context"), dict)
            and isinstance(record.get("decision"), dict)
        ):
            return True

    return False


def csv_has_rows(path):
    if not path.is_file():
        return False

    with path.open(encoding="utf-8-sig", newline="") as file:
        return next(csv.DictReader(file), None) is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=ROOT / "runs",
    )
    parser.add_argument(
        "--run",
        type=Path,
        action="append",
        help="Process a specific run instead; repeat for multiple runs.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "dpo_data",
    )
    parser.add_argument(
        "--model",
        default="openai/gpt-6.1-terra-pro",
        help="Candidate generation model.",
    )
    parser.add_argument("--n-candidates", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Contexts per run for candidate generation; 0 = all.",
    )
    parser.add_argument(
        "--bad-action-mode",
        default="mixed",
    )
    parser.add_argument(
        "--invalid-fraction",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--tokenizer-model",
        default="Qwen/Qwen3.5-2B",
    )
    parser.add_argument(
        "--thinking",
        choices=["off", "on"],
        default="off",
    )
    parser.add_argument(
        "--max-sequence-length",
        type=int,
        default=32768,
    )
    parser.add_argument(
        "--max-pairs-per-context",
        type=int,
        default=0,
    )
    args = parser.parse_args()

    if args.n_candidates < 1 or args.limit < 0:
        parser.error("Invalid candidate count or limit")

    if not 0 <= args.invalid_fraction <= 1:
        parser.error("--invalid-fraction must be between 0 and 1")

    csv.field_size_limit(2**31 - 1)

    for script in (
        "trace_to_csv.py",
        "generate_candidates.py",
        "candidates_to_csv.py",
        "score_candidates_and_generate_dpo_pairs.py",
    ):
        if not (ROOT / script).is_file():
            parser.error(f"Missing script: {ROOT / script}")

    if args.run:
        runs = [path.expanduser().resolve() for path in args.run]
        for path in runs:
            if not path.is_dir():
                parser.error(f"Run directory not found: {path}")
    else:
        runs_dir = args.runs_dir.expanduser().resolve()
        if not runs_dir.is_dir():
            parser.error(f"Runs directory not found: {runs_dir}")

        runs = sorted(
            path for path in runs_dir.iterdir()
            if path.is_dir()
        )

    runs = sorted(set(runs))

    # Every attempt gets its own output filenames.
    names = [path.name for path in runs]
    if len(names) != len(set(names)):
        parser.error("Selected runs have duplicate directory names")

    data_dir = args.data_dir.expanduser().resolve()
    trace_dir = data_dir / "dpo_trace_data"
    candidate_dir = data_dir / "dpo_candidates"
    pairs_dir = data_dir / "dpo_pairs"

    for directory in (trace_dir, candidate_dir, pairs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    candidate_csvs = []

    for index, run_directory in enumerate(runs, 1):
        print(
            f"\n[{index}/{len(runs)}] {run_directory.name}",
            flush=True,
        )

        if not has_decisions(run_directory):
            print("Skipping: no readable coordinator decisions.")
            continue

        name = run_directory.name
        trace_csv = trace_dir / f"{name}_trace.csv"
        candidate_json = candidate_dir / f"{name}_candidates.jsonl"
        candidate_csv = candidate_dir / f"{name}_candidates.csv"

        # Freeze the exported context once candidates exist so resuming
        # does not silently change the input used to generate them.
        if not csv_has_rows(trace_csv):
            if candidate_json.exists() and candidate_json.stat().st_size:
                raise RuntimeError(
                    f"Candidates exist but their trace CSV is missing or empty: "
                    f"{trace_csv}"
                )

            run(
                "trace_to_csv.py",
                run_directory,
                "--output", trace_csv,
                "--overwrite",
            )
        else:
            print(f"Reusing trace CSV: {trace_csv}")

        if not csv_has_rows(trace_csv):
            raise RuntimeError(f"No exported trace rows: {trace_csv}")

        # Existing candidates are reused by the generator's --resume.
        run(
            "generate_candidates.py",
            "--csv", trace_csv,
            "--output", candidate_json,
            "--model", args.model,
            "--n-candidates", args.n_candidates,
            "--seed", args.seed,
            "--limit", args.limit,
            "--bad-action-mode", args.bad_action_mode,
            "--invalid-fraction", args.invalid_fraction,
            "--resume",
        )

        if not candidate_json.is_file() or not candidate_json.stat().st_size:
            raise RuntimeError(f"No generated candidates: {candidate_json}")

        # Conversion is local and inexpensive; rebuild to include new records.
        run(
            "candidates_to_csv.py",
            "--input", candidate_json,
            "--output", candidate_csv,
            "--overwrite",
        )

        if not csv_has_rows(candidate_csv):
            raise RuntimeError(f"No candidate CSV rows: {candidate_csv}")

        candidate_csvs.append(candidate_csv)

    if not candidate_csvs:
        raise SystemExit("No candidate CSVs available for scoring.")

    # Pass explicit paths: do not accidentally include old experiments
    # or unrelated *_candidates.csv files from the output directory.
    run(
        "score_candidates_and_generate_dpo_pairs.py",
        "--inputs", *candidate_csvs,
        "--output-dir", pairs_dir,
        "--limit", 0,
        "--max-pairs-per-context", args.max_pairs_per_context,
        "--tokenizer-model", args.tokenizer_model,
        "--thinking", args.thinking,
        "--max-sequence-length", args.max_sequence_length,
    )

    final_csv = pairs_dir / "final_dpo_pairs.csv"
    if not csv_has_rows(final_csv):
        raise RuntimeError(
            f"The scorer produced no DPO pairs: {final_csv}. "
            "Inspect its scoring and length-filter output."
        )

    print(f"\nProcessed {len(candidate_csvs)} runs.")
    print(f"Scored actions: {pairs_dir / 'scored_actions.csv'}")
    print(f"Final DPO pairs: {final_csv}")


if __name__ == "__main__":
    main()