#!/usr/bin/env bash
set -Eeuo pipefail

# Run from the scripts folder.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Clear settings from previous Qwen runs.
export COORDINATOR_BASE_URL=""
unset ENV_PROFILE ENV_VERSION
export SKIP_EVALUATION=false

python collect_traces.py \
  --metadata-path ../data/metadata_test_final.csv \
  --task-container-dir ./multi-agent-environment \
  --repos-root ./swebench-lite-repos \
  --worktree-root ./swebench-lite-repos/worktrees_final_test_run \
  --coordinator-model openai/gpt-6.1-terra-pro \
  --coordinator-base-url "" \
  --condenser false \
  --coordinator-steps 25 \
  --worker-steps 25 \
  --max-response-tokens 8192 \
  --port 18002 \
  --runs-dir ../data/runs_test/final_test_run \
  --output-dir ../data/collections_test/final_test_run \
  --limit 0