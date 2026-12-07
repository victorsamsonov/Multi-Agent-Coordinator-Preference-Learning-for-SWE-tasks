#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR/multi-agent-environment"
cd "$PROJECT_DIR"

INSTANCE_ID="${1:-sqlfluff__sqlfluff-1733}"
IMAGE="${IMAGE:-cs329h-openhands:1.58.1}"
PYTHON="${PYTHON:-/home/vsamsonov/research/scripts/swebench/bin/python}"

METADATA_PATH="${METADATA_PATH:-../../data/dev_metadata.csv}"
WORKTREE_ROOT="${WORKTREE_ROOT:-../swebench-lite-repos/worktrees}"
DATASET="${DATASET:-SWE-bench/SWE-bench_Lite}"

# These are resolved automatically from the instance ID.
# Do not inherit a stale split from the parent collector.
SPLIT="auto"
ENV_METADATA_SPLIT="auto"

RECIPE_ENV_DIR="$PROJECT_DIR/.swebench-recipes"
ENV_RECIPE_PYTHON="${ENV_RECIPE_PYTHON:-$RECIPE_ENV_DIR/bin/python}"
ENV_METADATA_DATASET="${ENV_METADATA_DATASET:-princeton-nlp/SWE-bench_Lite}"

COORDINATOR_MODEL="${COORDINATOR_MODEL:-openai/gpt-6.1-terra-pro}"
WORKER_MODEL="${WORKER_MODEL:-openai/gpt-6.1-terra-pro}"
COORDINATOR_STEPS="${COORDINATOR_STEPS:-25}"
WORKER_STEPS="${WORKER_STEPS:-25}"

PORT="${PORT:-18001}"
MEMORY="${MEMORY:-4g}"
CPUS="${CPUS:-2}"

if [[ ! "$INSTANCE_ID" =~ ^[A-Za-z0-9_-][A-Za-z0-9_.-]*$ ]]; then
    echo "Invalid instance ID." >&2
    exit 1
fi

if [[ ! -x "$PYTHON" ]]; then
    echo "Python executable not found: $PYTHON" >&2
    exit 1
fi

for filename in \
    task_container.py \
    coordinator.py \
    env_setup.py \
    repo_tools.py \
    ../trace-processing/trace_to_csv.py
do
    if [[ ! -f "$PROJECT_DIR/$filename" ]]; then
        echo "Required file missing: $PROJECT_DIR/$filename" >&2
        exit 1
    fi
done

if [[ ! -f "$METADATA_PATH" ]]; then
    echo "Metadata CSV not found: $METADATA_PATH" >&2
    exit 1
fi

ATTEMPT="$(date +%Y%m%d-%H%M%S)-$("$PYTHON" -c \
    'import uuid; print(uuid.uuid4().hex[:8])')"

RUNS_DIR="${RUNS_DIR:-runs}"
RUN_NAME="${RUN_NAME_PREFIX:+${RUN_NAME_PREFIX}-}${INSTANCE_ID}-${ATTEMPT}"
RUN_DIR="$RUNS_DIR/$RUN_NAME"
STATE="$RUN_DIR/state.json"
EXPORT_DIR="$RUN_DIR/export"
MODEL_NAME="coordinator-$ATTEMPT"
RUN_METADATA="$RUN_DIR/task-metadata.csv"

# Train and test collectors use different prefixes.
export CONTAINER_PREFIX="${CONTAINER_PREFIX:-swe_train}"
if [[ ! "$CONTAINER_PREFIX" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$ ]]; then
    echo "Invalid CONTAINER_PREFIX: $CONTAINER_PREFIX" >&2
    exit 1
fi

START_ATTEMPTED=false
echo "Removing existing containers for $CONTAINER_PREFIX..."

docker ps -aq \
    --filter "label=cs329h.task-container" \
    --filter "label=cs329h.container-prefix=$CONTAINER_PREFIX" \
    | xargs -r docker rm -f
CONTAINERS_BEFORE=""

mkdir -p "$RUN_DIR"

collect_report() {
    local report="${MODEL_NAME}.${RUN_NAME}.json"

    if [[ -f "$report" ]]; then
        mkdir -p "$RUN_DIR/evaluation"
        mv -- "$report" "$RUN_DIR/evaluation/"
    fi
}

cleanup() {
    local exit_code=$?
    local stop_failed=false
    local current_ids=""
    local container_id=""
    local new_ids=()

    trap - EXIT
    set +e

    collect_report

    if [[ -f "$STATE" ]]; then
        if [[ -f "$RUN_DIR/traces/${INSTANCE_ID}--setup-error.json" ]]; then
            echo
            echo "Environment setup failed. Removing container after cleanup." >&2
            echo "Error: $RUN_DIR/traces/${INSTANCE_ID}--setup-error.json" >&2
            exit_code=1
        fi

        if [[ ! -f "$EXPORT_DIR/prediction.jsonl" ]]; then
            echo
            echo "Exporting partial work before cleanup..."

            "$PYTHON" task_container.py export \
                --state "$STATE" \
                --output "$EXPORT_DIR" \
                --model-name "$MODEL_NAME"

            if [[ $? -ne 0 ]]; then
                echo "Export failed. Continuing container removal." >&2
                exit_code=1
            fi
        fi

        if ! cp "$STATE" "$RUN_DIR/state-archived.json"; then
            echo "Could not archive state. Continuing container removal." >&2
            exit_code=1
        fi

        echo
        echo "[5/5] Removing task container"

        "$PYTHON" task_container.py stop \
            --state "$STATE" \
            --discard

        if [[ $? -ne 0 ]]; then
            echo "Normal container removal failed; attempting fallback." >&2
            stop_failed=true
            exit_code=1
        fi
    elif [[ "$START_ATTEMPTED" == true ]]; then
        # Startup may have created a container before writing state.json.
        stop_failed=true
        exit_code=1
    fi

    if [[ "$stop_failed" == true && "$START_ATTEMPTED" == true ]]; then
        if current_ids="$(docker ps -aq --no-trunc \
            --filter "label=cs329h.task-container=$INSTANCE_ID" \
    --filter "label=cs329h.container-prefix=$CONTAINER_PREFIX")"; then
            while IFS= read -r container_id; do
                [[ -z "$container_id" ]] && continue

                # Never remove a container present before this start attempt.
                if [[ $'\n'"$CONTAINERS_BEFORE"$'\n' != *$'\n'"$container_id"$'\n'* ]]; then
                    new_ids+=("$container_id")
                fi
            done <<< "$current_ids"

            if [[ "${#new_ids[@]}" -eq 1 ]]; then
                echo "Removing leftover container: ${new_ids[0]}"

                if ! docker rm -f "${new_ids[0]}"; then
                    echo "Fallback container removal failed." >&2
                    exit_code=1
                fi
            elif [[ "${#new_ids[@]}" -gt 1 ]]; then
                echo "Multiple new containers found; cannot identify this run safely." >&2
                printf '%s\n' "${new_ids[@]}" >&2
                exit_code=1
            fi
        else
            echo "Could not identify leftover container." >&2
            exit_code=1
        fi
    fi

    echo
    echo "Artifacts: $PROJECT_DIR/$RUN_DIR"
    echo "Evaluation logs: $PROJECT_DIR/logs/evaluation/$RUN_NAME"
    exit "$exit_code"
}

trap cleanup EXIT

echo "Task: $INSTANCE_ID"
echo "Attempt: $ATTEMPT"

echo
echo "[0/5] Preparing host recipe tools"

recipe_tools_ready() {
    "$ENV_RECIPE_PYTHON" - <<'PY'
import importlib.metadata
import huggingface_hub
import pyarrow.parquet
from swebench.harness.test_spec.python import make_env_script_list_py
from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS

assert importlib.metadata.version("swebench") == "4.1.0"
PY
}

if [[ "$ENV_RECIPE_PYTHON" == "$RECIPE_ENV_DIR/bin/python" ]]; then
    if [[ ! -x "$ENV_RECIPE_PYTHON" ]]; then
        echo "Creating reusable recipe environment..."
        "$PYTHON" -m venv "$RECIPE_ENV_DIR"
    fi

    if ! recipe_tools_ready >/dev/null 2>&1; then
        echo "Installing recipe tools..."

        "$ENV_RECIPE_PYTHON" -m pip install \
            "swebench==4.1.0" \
            huggingface_hub \
            pyarrow \
            2>&1 | tee "$RUN_DIR/recipe-bootstrap.log"

        recipe_tools_ready
    else
        echo "Reusing recipe environment."
    fi
else
    if [[ ! -x "$ENV_RECIPE_PYTHON" ]]; then
        echo "Recipe Python not found: $ENV_RECIPE_PYTHON" >&2
        exit 1
    fi

    if ! recipe_tools_ready; then
        echo "Custom recipe interpreter is missing required packages." >&2
        echo "Required: swebench==4.1.0, huggingface_hub, pyarrow" >&2
        exit 1
    fi
fi

echo
echo "Resolving the task's original dataset split..."

# Write results to a file rather than parsing library output from stdout.
"$ENV_RECIPE_PYTHON" - \
    "$INSTANCE_ID" \
    "$DATASET" \
    "$ENV_METADATA_DATASET" \
    "$RUN_DIR/dataset-split.json" <<'PY'
import json
from pathlib import Path
import re
import sys

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

instance_id, evaluation_dataset, environment_dataset, output = sys.argv[1:]


def canonical_dataset(name):
    if name == "SWE-bench/SWE-bench_Lite":
        return "princeton-nlp/SWE-bench_Lite"
    return name


api = HfApi()
resolved = {}


def find_split(dataset):
    dataset = canonical_dataset(dataset)

    if dataset in resolved:
        return resolved[dataset]

    revision = api.dataset_info(dataset).sha
    files = api.list_repo_files(
        repo_id=dataset,
        repo_type="dataset",
        revision=revision,
    )

    matches = []

    for split in ("dev", "test", "train"):
        pattern = re.compile(
            rf"^{re.escape(split)}(?:-\d+-of-\d+)?\.parquet$"
        )
        shards = sorted(
            filename
            for filename in files
            if pattern.fullmatch(Path(filename).name)
        )

        for filename in shards:
            local_path = hf_hub_download(
                repo_id=dataset,
                repo_type="dataset",
                revision=revision,
                filename=filename,
            )

            # Read only task IDs. Benchmark patches and tests are not
            # supplied to the coordinator by this lookup.
            instance_ids = pq.ParquetFile(local_path).read(
                columns=["instance_id"]
            )["instance_id"].to_pylist()

            matches.extend(
                split
                for value in instance_ids
                if value == instance_id
            )

    if len(matches) != 1:
        raise SystemExit(
            f"Expected exactly one occurrence of {instance_id!r} "
            f"in {dataset}; found split matches {matches}. "
            "Check the dataset and instance ID."
        )

    result = {
        "dataset": dataset,
        "revision": revision,
        "split": matches[0],
    }
    resolved[dataset] = result
    return result


evaluation = find_split(evaluation_dataset)
environment = find_split(environment_dataset)

Path(output).write_text(
    json.dumps(
        {
            "instance_id": instance_id,
            "evaluation": evaluation,
            "environment": environment,
        },
        indent=2,
    ) + "\n",
    encoding="utf-8",
)

print(f"Evaluation split: {evaluation['split']}")
print(f"Environment metadata split: {environment['split']}")
PY

SPLIT="$("$PYTHON" - "$RUN_DIR/dataset-split.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as file:
    print(json.load(file)["evaluation"]["split"])
PY
)"

ENV_METADATA_SPLIT="$("$PYTHON" - "$RUN_DIR/dataset-split.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as file:
    print(json.load(file)["environment"]["split"])
PY
)"

export SPLIT ENV_METADATA_SPLIT

echo
echo "Resolving task setup metadata..."

"$ENV_RECIPE_PYTHON" - \
    "$METADATA_PATH" \
    "$INSTANCE_ID" \
    "$RUN_METADATA" \
    "$ENV_METADATA_DATASET" \
    "$ENV_METADATA_SPLIT" <<'PY'
import csv
import json
import os
from pathlib import Path
import sys

from env_setup import resolve_metadata

metadata_path, instance_id, output_path, dataset, split = sys.argv[1:]

csv.field_size_limit(2**31 - 1)

with open(metadata_path, encoding="utf-8-sig", newline="") as file:
    matches = [
        row for row in csv.DictReader(file)
        if row["instance_id"] == instance_id
    ]

if len(matches) != 1:
    raise SystemExit(
        f"Expected one metadata row for {instance_id}; found {len(matches)}."
    )

original = matches[0]

fields = [
    "instance_id",
    "repo",
    "base_commit",
    "problem_statement",
    "version",
    "environment_setup_commit",
]
row = {key: original.get(key, "") for key in fields}

for key in ("instance_id", "repo", "base_commit", "problem_statement"):
    if not row[key]:
        raise SystemExit(f"Task metadata is missing {key}.")

version_override = os.getenv("ENV_VERSION")
profile_path = os.getenv("ENV_PROFILE")

if version_override:
    row["version"] = version_override

if profile_path:
    profile = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    if not row["version"]:
        row["version"] = profile.get("version", "explicit")
else:
    setup = resolve_metadata(
        {
            key: row[key]
            for key in (
                "instance_id",
                "repo",
                "base_commit",
                "version",
                "environment_setup_commit",
            )
            if row[key]
        },
        dataset,
        split,
    )
    row["version"] = setup["version"]
    row["environment_setup_commit"] = (
        setup.get("environment_setup_commit")
        or row["environment_setup_commit"]
    )

    if setup.get("metadata_source"):
        provenance_path = Path(output_path).with_suffix(".source.json")
        provenance_path.write_text(
            json.dumps(setup["metadata_source"], indent=2),
            encoding="utf-8",
        )

with open(output_path, "w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerow(row)

print(f"Repository: {row['repo']}")
print(f"Version: {row['version']}")
print(f"Resolved metadata: {output_path}")
PY

BASE_COMMIT="$("$PYTHON" - "$RUN_METADATA" <<'PY'
import csv
import sys

csv.field_size_limit(2**31 - 1)

with open(sys.argv[1], encoding="utf-8", newline="") as file:
    print(next(csv.DictReader(file))["base_commit"])
PY
)"

echo
echo "[1/5] Starting task container"

# Record existing task containers so failure cleanup cannot remove them.
CONTAINERS_BEFORE="$(docker ps -aq --no-trunc \
    --filter "label=cs329h.task-container=$INSTANCE_ID" \
    --filter "label=cs329h.container-prefix=$CONTAINER_PREFIX")"
START_ATTEMPTED=true

"$PYTHON" task_container.py start \
    --worktree "$WORKTREE_ROOT/$INSTANCE_ID" \
    --instance-id "$INSTANCE_ID" \
    --base-commit "$BASE_COMMIT" \
    --image "$IMAGE" \
    --state "$STATE" \
    --port "$PORT" \
    --memory "$MEMORY" \
    --cpus "$CPUS"

echo
echo "[2/5] Preparing task environment and running coordinator"

"$PYTHON" coordinator.py \
    --state "$STATE" \
    --metadata-path "$RUN_METADATA" \
    --traces-dir "$RUN_DIR/traces" \
    --env-recipe-python "$ENV_RECIPE_PYTHON" \
    --env-metadata-dataset "$ENV_METADATA_DATASET" \
    --env-metadata-split "$ENV_METADATA_SPLIT" \
    --coordinator-model "$COORDINATOR_MODEL" \
    --worker-model "$WORKER_MODEL" \
    --max-turns "$COORDINATOR_STEPS" \
    --worker-steps "$WORKER_STEPS" \
    2>&1 | tee "$RUN_DIR/coordinator.log"

echo
echo "[3/5] Exporting candidate patch"

"$PYTHON" task_container.py export \
    --state "$STATE" \
    --output "$EXPORT_DIR" \
    --model-name "$MODEL_NAME"

echo
echo "[4/5] Running SWE-bench evaluation"

"$PYTHON" -m swebench.harness.run_evaluation \
    --dataset_name "$DATASET" \
    --split "$SPLIT" \
    --predictions_path "$EXPORT_DIR/prediction.jsonl" \
    --instance_ids "$INSTANCE_ID" \
    --max_workers 1 \
    --run_id "$RUN_NAME" \
    2>&1 | tee "$RUN_DIR/evaluation.log"

collect_report

echo
echo "Evaluation finished. Check the report's resolved field."