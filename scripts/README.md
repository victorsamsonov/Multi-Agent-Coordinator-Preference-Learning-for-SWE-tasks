# Toy experiment: coordinator traces to DPO pairs

This guide runs one SWE-bench Lite task, records the coordinator's decisions,
and turns them into synthetic preference pairs. It stops at `dpo_pairs.csv`;
it does not train a model. Run all commands from the repository's `scripts/`
directory. The example uses a new `../data/toy_run/experiment-01` directory
so it does not mix with other attempts; choose another fresh name if that
directory already exists.

## 1. Prepare the environment

You need Git, a working Docker installation, network access to GitHub and
Hugging Face, and an OpenRouter API key with access to the models below. Trace
collection, candidate generation, and scoring make paid model calls. Task
environment setup and SWE-bench evaluation can also take significant time,
disk space, and CPU resources.

For a new Python environment (the examples use Python 3.12):

```bash
python3 -m venv swebench
./swebench/bin/python -m pip install -r requirements.txt python-dotenv jsonschema transformers
```

If `swebench/` already exists, use a suitable existing environment instead of
recreating it. The scorer downloads the Qwen tokenizer and requires a
`transformers` version that supports Qwen3.5. The task runner also creates a
separate host recipe environment as needed.

Build the OpenHands image expected by the task runner:

```bash
docker build -t cs329h-openhands:1.58.1 multi-agent-environment
```

Set the API key in your shell without committing it:

```bash
export OPENROUTER_API_KEY="YOUR_OPENROUTER_API_KEY"
```

**Container safety:** `task_run.sh` removes existing containers with its
task-container label and the configured `CONTAINER_PREFIX` at startup. Do not
run it alongside other experiments using the same prefix. You can set a unique
`CONTAINER_PREFIX` in the shell before collection.

## 2. Collect a coordinator trace

```bash
./swebench/bin/python collect_traces.py \
  --metadata-path ../data/toy_run/experiment-01/metadata/dev_metadata.csv \
  --coordinator-model openai/gpt-6.1-terra-pro \
  --condenser false \
  --coordinator-steps 10 \
  --worker-steps 15 \
  --max-response-tokens 8192 \
  --runs-dir ../data/toy_run/experiment-01/runs \
  --output-dir ../data/toy_run/experiment-01/collection \
  --limit 1
```

The collector selects at most one pending task, clones its repository if
needed, creates a clean worktree at the base commit, and launches the
containerized coordinator and workers. The worker model is fixed to
`openai/gpt-6.1-terra-pro`; the limits above are for a small demonstration,
not the report's full experiment. Add `--dry-run` to preview task selection,
or `--instance-id ID` to choose a specific task from the CSV.

The task runner currently exports a patch **and runs SWE-bench evaluation**,
even though the collector sets `SKIP_EVALUATION=true`. A completed run is
therefore not just trace collection. The attempt ledger and logs are under
`experiment-01/collection/`; each task run under `experiment-01/runs/`
contains a `traces/` directory with decision JSON and readable Markdown, plus
other run artifacts. Inspect the ledger and logs if collection fails. On
rerun, the collector skips completed attempts whose decision files still exist
and retries failed or partial attempts; use a new output directory for a
separate experiment.

## 3. Generate and score candidate actions

After collecting at least one run with decision traces:

```bash
./swebench/bin/python trace-processing/traces_to_dpo.py \
  --runs-dir ../data/toy_run/experiment-01/runs \
  --data-dir ../data/toy_run/dpo_data \
  --n-candidates 4
```

For each selected run, the wrapper:

1. Exports one decision context per row using `trace_to_csv.py`.
2. Uses GPT-6.1 Terra Pro to generate four alternative next actions per
   context with sampled target severities. These are generation targets,
   not preference labels. The original trace action is also available to the
   scorer.
3. Converts the candidate JSONL into a CSV with `full_record_json`.
4. Uses the GPT-6 Luna Decisions API to assess action quality, usability,
   context sufficiency, and pairwise preferences. The scorer validates tool
   schemas, constructs pairs, and formats them with the Qwen3.5-2B tokenizer.

The wrapper defaults to all contexts (`--limit 0`), a seed of 42 for candidate
generation, a 32,768-token formatting limit, and all selected pairs per
context. Use `--limit 1` for a cheaper one-context smoke test; the limit is per
run. The wrapper passes the generation seed to the generator, but the scorer
uses its own default seed. A rerun reuses existing trace CSVs and resumes
candidate generation when settings match; scoring caches matching judge
requests but rewrites its output CSVs. Use a fresh data directory when
changing experiment settings.

**Known wrapper issue:** the scorer writes `dpo_pairs/dpo_pairs.csv`, but the
wrapper then checks for `dpo_pairs/final_dpo_pairs.csv`. Consequently the
wrapper currently exits with an error at the final check even if scoring
succeeded. Inspect `dpo_pairs.csv` and the scorer's output rather than assuming
the error means the pair file was not created. Other errors can stop the
pipeline earlier and should be investigated separately.

## 4. Inspect the outputs

Under `../data/toy_run/experiment-01/dpo_data/`:

| Path | Contents |
| --- | --- |
| `dpo_trace_data/*_trace.csv` | Coordinator contexts, recorded actions, tool schemas, and metadata. |
| `dpo_candidates/*_candidates.jsonl` | Generated candidate sets; failed generations are recorded separately in `*.errors.jsonl`. |
| `dpo_candidates/*_candidates.csv` | Readable candidates and their structured records for the scorer. |
| `dpo_pairs/scored_actions.csv` | Judge scores, usability probabilities, and validation information. |
| `dpo_pairs/dpo_pairs.csv` | Preference comparisons, structured context and completions, and Qwen-formatted training fields. |
| `dpo_pairs/.judge_cache/` | Cached decision-model responses. |

The scorer can produce no pairs, for example if no comparisons qualify. Check
`training_eligible`, `format_error`, `pair_status`, and
`passes_strict_filters` before using rows for training. By default, the scorer
may retain a special original-versus-worst comparison even if it fails the
strict filters, so `training_eligible` alone does not guarantee that all
quality thresholds passed. Decision-model scores are synthetic judgments,
not measurements of task resolution.
