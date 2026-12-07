# filter_dpo_pairs.py
import argparse
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--min-score", type=float, default=3.0)
parser.add_argument("--min-margin", type=float, default=0.75)
args = parser.parse_args()

df = pd.read_csv(args.input)

for column in ("chosen_score", "rejected_score"):
    if column not in df.columns:
        raise ValueError(
            f"Column '{column}' not found. "
            f"Available columns: {list(df.columns)}"
        )

# Missing or invalid scores are excluded.
chosen = pd.to_numeric(df["chosen_score"], errors="coerce")
rejected = pd.to_numeric(df["rejected_score"], errors="coerce")
margin = chosen - rejected

# Both thresholds are strict: scores must be above them.
filtered = df.loc[
    (chosen > args.min_score)
    & (margin > args.min_margin)
].copy()

filtered.to_csv(args.output, index=False)

print(f"Kept: {len(filtered)}")
print(f"Removed: {len(df) - len(filtered)}")
print(f"Saved: {args.output}")