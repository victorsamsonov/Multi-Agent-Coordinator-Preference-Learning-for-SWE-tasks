# Toy experiment: coordinator traces to DPO pairs

This guide runs one SWE-bench Lite task, records the coordinator's decisions,
and turns them into synthetic preference pairs. It stops at `dpo_pairs.csv`;
it does not train a model. Run all commands from the repository's `scripts/`
directory. The example uses a new `../data/toy_run` directory
so it does not interfere with other attempts.

## 1. Prepare the environment

You need `uv`, Git, a working Docker installation, network access to GitHub and
Hugging Face, and an OpenRouter API key with access to the models below. Trace
collection, candidate generation, and scoring make paid model calls. Task
environment setup and SWE-bench evaluation can also take significant time,
disk space, and CPU resources.

For a new Python environment (the examples use Python 3.12):

```bash
uv venv --python 3.12 swebench
uv pip install --python swebench/bin/python -r requirements.txt python-dotenv jsonschema transformers
```

If `swebench/` already exists, use a suitable existing environment instead of
recreating it. The scorer downloads the Qwen tokenizer and requires a
`transformers` version that supports Qwen3.5. The task runner also creates a
separate host recipe environment as needed.

Build the OpenHands image expected by the task runner:

```bash
docker build -t cs329h-openhands:1.58.1 multi-agent-environment
```

Create `scripts/.env` from the example in the `scripts/` directory, unless
you already have one:

```bash
cp -n .env.example .env
```

Edit `.env` and replace `YOUR_KEY` with your OpenRouter API key. Load the
settings into your shell so the collector and its subprocesses can use them:

```bash
set -a
source .env
set +a
```

Do not commit `.env` or share your API key.

**Container safety:** `task_run.sh` removes existing containers with its
task-container label and the configured `CONTAINER_PREFIX` at startup. Do not
run it alongside other experiments using the same prefix. You can set a unique
`CONTAINER_PREFIX` in the shell before collection.

## 2. Load task metadata (optional)

The repository already includes the SWE-bench Lite dev and test metadata at
`../data/metadata/dev_metadata.csv` and `../data/metadata/test_metadata.csv`.
The example below uses the existing dev CSV, so you can skip this section.
The repository also includes a 30-task test sample at
`../data/metadata/metadata_test_final.csv`.

To load the dev and test splits from Hugging Face from scratch, run the
following after preparing the environment. These commands write to a separate
directory and do not overwrite the metadata in the repository:

```bash
mkdir -p ../data/toy_run/metadata
./swebench/bin/python load_task_metadata.py \
  --split dev --output ../data/toy_run/metadata --name dev_metadata
./swebench/bin/python load_task_metadata.py \
  --split test --output ../data/toy_run/metadata --name test_metadata
```

The loader downloads `princeton-nlp/SWE-bench_Lite` and writes the named CSVs
in the output directory, which must already exist. It does not pin a dataset
revision, so regenerated metadata may differ if the upstream dataset changes.
To create a 30-task test sample from the downloaded test split:

```bash
./swebench/bin/python ../data/sample_final_test.py \
  --metadata-path ../data/toy_run/metadata/test_metadata.csv \
  --num-test-tasks 30 \
  --output-path ../data/toy_run/metadata/metadata_test_final.csv
```

The sampling script uses seed 42. To collect traces using regenerated metadata,
pass the appropriate CSV to `--metadata-path` in the next section.

## 3. Collect a coordinator trace

Note that this is not expected to complete the task, fir the training set, the run was executed with 30 coordinator steps and 45 worker steps to provide a large enough budget to collect relevant data.

```bash
./swebench/bin/python collect_traces.py \
  --metadata-path ../data/metadata/dev_metadata.csv \
  --coordinator-model openai/gpt-6.1-terra-pro \
  --condenser false \
  --coordinator-steps 3 \
  --worker-steps 15 \
  --max-response-tokens 8192 \
  --runs-dir ../data/toy_run/ \
  --output-dir ../data/toy_run/collection \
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

## 4. Generate and score candidate actions

After collecting at least one run with decision traces:

```bash
./swebench/bin/python trace-processing/traces_to_dpo.py \
  --runs-dir ../data/toy_run \
  --data-dir ../data/toy_run/dpo_data \
  --n-candidates 1
```

For each selected run, the wrapper:

1. Exports one decision context per row using `trace_to_csv.py`.
2. Uses GPT-6.1 Terra Pro to generate alternative next actions per
   context with sampled target severities. These are generation targets,
   not preference labels. Essentially we have a diverse set of data that can result in different preference pairs. The original trace action is also available to the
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

The wrapper checks that `dpo_pairs/dpo_pairs.csv` contains at least one pair
after scoring. If it does not, inspect the scorer's output for details.

## 5. Inspect the outputs

Under `../data/toy_run/dpo_data/`:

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

For the full experiment's stricter dataset, the chosen-action quality cutoff
was **above 3.5**, with a margin above 0.75. Some saved figure labels say
3.75; see the [full experiment guide](../README.md#full-experiment) for the
correction and filtering command.
