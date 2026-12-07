import argparse
import pandas as pd

SEED = 42


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--metadata-path", required=True)
    parser.add_argument("--num-test-tasks", type=int, default=30)
    parser.add_argument(
        "--output-path",
        default="metadata_test_final.csv"
    )

    args = parser.parse_args()

    metadata = pd.read_csv(args.metadata_path)

    if not 0 < args.num_test_tasks <= len(metadata):
        raise ValueError(
            f"Requested {args.num_test_tasks} tasks, "
            f"but only {len(metadata)} are available."
        )

    # Randomly sample N tasks without replacement
    test = metadata.sample(
        n=args.num_test_tasks,
        random_state=SEED,
        replace=False
    )

    test.to_csv(args.output_path, index=False)

    print(f"Available tasks: {len(metadata)}")
    print(f"Sampled tasks: {len(test)}")
    print(f"Random seed: {SEED}")
    print(f"Saved to: {args.output_path}")


if __name__ == "__main__":
    main()