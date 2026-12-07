# Multi-Agent Coordiantor Preference learning for SWE tasks

I acknowledge using AI to help guide the implementation of this project.

## Third-party software

- [vLLM](https://github.com/vllm-project/vllm), used to serve the model, is
  licensed under the [Apache License, Version 2.0](https://github.com/vllm-project/vllm/blob/main/LICENSE).
- [OpenHands Software Agent SDK](https://github.com/OpenHands/software-agent-sdk),
  used for the coordinator and task environment, is licensed under the
  [MIT License](https://github.com/OpenHands/software-agent-sdk/blob/v1.58.1/LICENSE).
  Copyright (c) 2026 OpenHands contributors.

These licenses apply to the respective third-party software, not automatically
to this repository. Other dependencies and models may have their own licenses.

## Repository structure

| Path | Contents |
| --- | --- |
| `scripts/` | Scripts for selecting SWE-bench tasks, running the coordinator and collecting traces. See `scripts/README.md` for setup and examples. |
| `scripts/multi-agent-environment/` | Coordinator, task container and environment setup code. |
| `scripts/trace-processing/` | Scripts that turn traces into candidate actions and DPO preference pairs. |
| `qwen-fine-tuning-dpo/` | The Qwen training script, requirements and training guide. Training runs are saved separately. |
| `qwen-serving/` | The guide and requirements for serving a Qwen adapter with vLLM. |
| `data/` | Task metadata, preference data, analysis scripts and saved results. |
| `data/metadata/` | SWE-bench task lists used for collection and testing. |
| `data/dpo_data_final/` | Final preference data, scores and review files. |
| `data/analysis/` | Saved plots and summary tables. |
| `experimentation/` | Notebooks used to explore data and run tests. |
| `earlier_tests_metadata/` | Metadata from earlier coordinator tests. |

Some run files, model outputs, environments and downloaded repositories are
created locally and may not be included in a fresh checkout. The individual
guides describe where each command saves its output.

Scripts that use random sampling or training have default seeds set; you do
not need to change them to follow the examples. Seeds do not guarantee identical
results, especially for model responses and across different hardware.

## Toy experiment (quickstart)

This toy experiment is the quickstart: it runs a small-scale version of the
workflow to help you get familiar with the repository. The author reproduced
the toy setup in a new environment.

1. [Collect traces and generate DPO pairs](scripts/README.md).
2. [Train a toy Qwen DPO adapter (can skip and use QLoRA adapters I added to my hf repository)](qwen-fine-tuning-dpo/README.md).
3. [Serve a Qwen coordinator adapter](qwen-serving/README.md).

## Full experiment

**To skip trace collection and DPO pair generation**, use the existing files
in [`data/dpo_data_final/dpo_pairs/`](data/dpo_data_final/dpo_pairs/):
`dpo_pairs.csv` and `dpo_pairs_filtered.csv`. Start at step 3 and set the input
paths as shown there. You can also skip training by using the published
adapters linked in the [serving guide](qwen-serving/README.md).

The commands below provide an end-to-end way to rerun the workflow from the
checked-in task lists. Collecting traces and generating DPO pairs takes
approximately **4–5 hours**, depending on the machine, API response times,
task setup and failures; training and evaluation take additional time. These
steps use paid OpenRouter calls. SWE-bench evaluation also needs Docker,
network access, and significant CPU, memory, and disk space. Training and
serving require a compatible NVIDIA GPU. The exact original task attempts,
package versions, and training settings are not all pinned, so this is not a
guarantee of reproducing every reported number or plot. Model responses and
hardware can change results even with the default seeds.

Run the following commands from the repository root unless a step says
otherwise. Use new output directories for a new experiment; the collector and
training scripts can resume previous work.

### Paper experiment details and reported results

The report describes 23 dev tasks for collecting training traces and a sample
of 30 SWE-bench Lite test tasks. It uses GPT-6.1 Terra Pro for training-trace
coordinators and for workers in all tests. Four candidate actions are generated
per recorded coordinator context. The scorer's default context sufficiency,
action validity, and pairwise preference probability thresholds are 0.8, 0.9,
and 0.75, respectively. The report compares Qwen3.5-2B base, two QLoRA/DPO
adapters, and a GPT-6.1 Terra Pro coordinator. The 30/45 collection budget
below follows the report's methods and reproducibility sections.

**Cutoff correction:** the stricter filtered dataset used a chosen-action
quality score **above 3.5**, not 3.75. Some saved figure labels still refer to
3.75; those labels should be read as the 3.5-cutoff experiment. In
the supplied files, applying `chosen_score > 3.5` and a score margin above
0.75 to `dpo_pairs.csv` selects the same 262 pair identities as
`dpo_pairs_filtered.csv`.

The experiments were run on an Ubuntu machine. The report describes training
on an RTX 4070 with 8 GB VRAM, a batch size of 1, gradient accumulation of 4,
a 29,000-token cutoff, and 16 validation pairs.
It reports approximately $200 in trace-collection costs across experiments;
this is historical, not a quote for a new run. The 4–5 hour estimate above is
not independently verified for a fresh setup. Runtime, memory and cost depend
on task failures, sequence lengths, API prices, and hardware; an 8 GB GPU is
not guaranteed to fit every input. Disk, CPU and RAM requirements have not
been measured for a fresh run.

For reference, the paper reports 3/20 resolved tasks for base Qwen, 3/19 for
the 3.0-cutoff run, and 4/22 for the stricter 3.5-cutoff run. These denominators count
tasks with known outcomes, not all selected tasks, and the sets may differ;
they are not an exact-match acceptance target for a new run. See the paper's
limitations before interpreting the differences.

Required external data and models: [SWE-bench Lite](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite)
and [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B). The task lists and
precomputed pairs in `data/` can be used without regenerating the dataset.

The paper also links two archives of the original runs:

- [`runs.zip` — training-data trace collection](https://office365stanford-my.sharepoint.com/my?viewid=8ee43ffc%2Dfc33%2D410f%2D84ed%2Ddf21d4006576&id=%2Fpersonal%2Fvsamsono%5Fstanford%5Fedu%2FDocuments%2Fruns%2Ezip&parent=%2Fpersonal%2Fvsamsono%5Fstanford%5Fedu%2FDocuments): runs used to collect the initial coordinator traces for the training data.
- [`runs_test.zip` — test runs](https://office365stanford-my.sharepoint.com/my?viewid=8ee43ffc%2Dfc33%2D410f%2D84ed%2Ddf21d4006576&id=%2Fpersonal%2Fvsamsono%5Fstanford%5Fedu%2FDocuments%2Fruns%5Ftest%2Ezip&parent=%2Fpersonal%2Fvsamsono%5Fstanford%5Fedu%2FDocuments): test runs for base Qwen, both fine-tuned Qwen models, and the Terra coordinator.

These external SharePoint archives are available to faculty; other users may
need permission. They are not included in a fresh Git checkout.

#### Paper figures and review data

| Paper output | Saved output | How it is produced |
| --- | --- | --- |
| 3.5-cutoff training and validation loss (saved filename says 3.75) | [`data/analysis/loss_01_qwen_2b_filtered_dpo_3_75_winning_action_quality_score_and_gte_0_75_quality_marg.png`](data/analysis/loss_01_qwen_2b_filtered_dpo_3_75_winning_action_quality_score_and_gte_0_75_quality_marg.png) | Training loss CSVs and `data/analyze_experiments.py` in step 5. |
| 3.0-cutoff training and validation loss | [`data/analysis/loss_02_qwen_2b_filtered_dpo_3_0_winning_action_quality_score_and_gte_0_75_quality_margi.png`](data/analysis/loss_02_qwen_2b_filtered_dpo_3_0_winning_action_quality_score_and_gte_0_75_quality_margi.png) | Training loss CSVs and `data/analyze_experiments.py` in step 5. |
| Tasks solved | [`data/analysis/tasks_solved.png`](data/analysis/tasks_solved.png) | SWE-bench evaluation reports and `data/analyze_experiments.py` in step 5. |
| Delegation and recovery | [`data/analysis/trace_comparison.png`](data/analysis/trace_comparison.png) | Coordinator step JSON files and `data/analyze_experiments.py` in step 5. |
| Decision-model trace scores | [`data/analysis/coordinator_trace_scores.png`](data/analysis/coordinator_trace_scores.png) | Score CSVs from `data/score_traces.py` and `data/trace_evaluation.ipynb` in step 5. |
| Human review | [`data/dpo_data_final/developer_review_30.csv`](data/dpo_data_final/developer_review_30.csv) and `developer_review_30_final.ods` | Review data; `data/create_human_review.py` creates a new review sheet, not the original human judgments. |

The human-review document was generated with
[`data/create_human_review.py`](data/create_human_review.py). In the generated
sheet, `option_1` (action 1) is the synthetic winning action and `option_2`
(action 2) is the losing action. Reviewers were not told this mapping. The
script samples review examples but does not randomize the option order.

The saved plots and summaries are available for inspection. Original traces and
evaluation reports are available in the linked archives rather than a fresh
checkout; training-loss CSVs are not included in the tracked inputs. New runs
produce new plots, with filenames based on their manifest labels. The notebook
currently saves its trace-score plot as
`cooridnator_trace_scores.png`, which differs from the saved paper figure's
filename. See [submission progress](SUBMISSION_PROGRESS.md) for remaining
differences and checks.

### 1. Set up trace collection

Install `uv`, Git, Docker, and an NVIDIA driver. For a fresh setup, create the
collection environment and build the task image (if `scripts/swebench/` already
exists, use a suitable existing environment instead of recreating it):

```bash
cd scripts
uv venv --python 3.12 swebench
uv pip install --python swebench/bin/python -r requirements.txt python-dotenv jsonschema transformers
docker build -t cs329h-openhands:1.58.1 multi-agent-environment
cp -n .env.example .env
```

Edit `scripts/.env` and replace `YOUR_KEY` with an OpenRouter API key that has
access to `openai/gpt-6.1-terra-pro` and `openai/gpt-6-luna-decisions`. Do not
commit the key. Then, from `scripts/`, load it into the shell:

```bash
set -a
source .env
set +a
```

The commands use the checked-in `data/metadata/dev_metadata.csv` for training
data and `data/metadata/metadata_test_final.csv` for testing. To download the
upstream SWE-bench Lite metadata and sample a new test list instead, see
[metadata setup](scripts/README.md#2-load-task-metadata-optional); upstream
data is not pinned and the resulting lists may differ. Step 1 is also needed
for the test runs even if you skip training-data collection.

### 2. Collect training traces and generate DPO pairs

From `scripts/`, run all tasks in the dev metadata using **30 coordinator
steps and 45 worker steps**. The collector also runs SWE-bench evaluation,
even though it sets `SKIP_EVALUATION=true`:

```bash
./swebench/bin/python collect_traces.py \
  --metadata-path ../data/metadata/dev_metadata.csv \
  --coordinator-model openai/gpt-6.1-terra-pro \
  --condenser false \
  --coordinator-steps 30 \
  --worker-steps 45 \
  --max-response-tokens 8192 \
  --runs-dir ../data/reproduction/training_runs \
  --output-dir ../data/reproduction/training_collection \
  --limit 0
```

Add `--dry-run` to preview task selection. The task runner removes existing
task containers with the configured `CONTAINER_PREFIX` at startup; do not run
experiments concurrently with the same prefix. Check the collection ledger
and logs for failed or partial runs before proceeding. A rerun skips completed
tasks and retries failed or partial ones.

Next, run `traces_to_dpo.py` on the collected runs:

```bash
./swebench/bin/python trace-processing/traces_to_dpo.py \
  --runs-dir ../data/reproduction/training_runs \
  --data-dir ../data/reproduction/dpo_data \
  --n-candidates 4
```

This exports trace contexts, generates four candidate actions per context,
scores them, and writes `../data/reproduction/dpo_data/dpo_pairs/dpo_pairs.csv`
and `scored_actions.csv`. It uses the default seed and processes all contexts.
Scoring can produce no usable pairs; inspect its output and the pair fields
described in the [trace-processing guide](scripts/README.md#5-inspect-the-outputs).
The output directory reuses trace exports and candidate generations on reruns;
use a fresh directory when changing settings.

To create a more restrictive pair file for a second training run:

```bash
./swebench/bin/python ../data/filter_dpo_pairs.py \
  --input ../data/reproduction/dpo_data/dpo_pairs/dpo_pairs.csv \
  --output ../data/reproduction/dpo_data/dpo_pairs/dpo_pairs_filtered.csv \
  --min-score 3.5 --min-margin 0.75
```

This filter uses **strictly greater than** both thresholds. The files in
`data/dpo_data_final/dpo_pairs/` are the supplied data for the reported runs;
newly generated pairs and filtered results may differ. The paper describes
the margin as at least 0.75, whereas this script requires a margin above 0.75.

### 3. Train the Qwen adapters

Set up the training environment and a CUDA-compatible PyTorch installation as
described in the [training guide](qwen-fine-tuning-dpo/README.md#requirements).
From `qwen-fine-tuning-dpo/`, select the pair files. To use the checked-in
files and skip step 2:

```bash
export PAIRS_V1="../data/dpo_data_final/dpo_pairs/dpo_pairs.csv"
export PAIRS_V2="../data/dpo_data_final/dpo_pairs/dpo_pairs_filtered.csv"
```

Or, if you completed step 2, use your newly generated files:

```bash
export PAIRS_V1="../data/reproduction/dpo_data/dpo_pairs/dpo_pairs.csv"
export PAIRS_V2="../data/reproduction/dpo_data/dpo_pairs/dpo_pairs_filtered.csv"
```

Run the following from `qwen-fine-tuning-dpo/`. Each command first checks its
input without loading model weights, then trains for the default one epoch
with a default 16-pair validation set:

```bash
for variant in v1 v2; do
  if [ "$variant" = v1 ]; then pairs="$PAIRS_V1"; else pairs="$PAIRS_V2"; fi
  ./.dpo-venv-clean/bin/python dpo_training_script.py \
    --csv "$pairs" --output-dir "training-runs/reproduction-$variant" \
    --model Qwen/Qwen3.5-2B --max-length 29000 --prepare-only || break
  ./.dpo-venv-clean/bin/python dpo_training_script.py \
    --csv "$pairs" --output-dir "training-runs/reproduction-$variant" \
    --model Qwen/Qwen3.5-2B --max-length 29000 || break
done
```

These are runnable settings, not a verified record of the exact original
training settings. The CSV must contain enough eligible training pairs and 16
validation pairs shorter than 8,192 tokens. The length limit also depends on
GPU memory. See the training guide for validation, memory, and resume details.
The adapters are saved under `training-runs/reproduction-v1/adapter` and
`training-runs/reproduction-v2/adapter`.

### 4. Serve and test the models

Follow the [serving guide](qwen-serving/README.md) to set up vLLM. Set
`ADAPTER_PATH` to the absolute path of `reproduction-v1/adapter` and start the
server using its command. For example, from the repository root in the serving
terminal:

```bash
cd qwen-serving
export ADAPTER_PATH="$(pwd)/../qwen-fine-tuning-dpo/training-runs/reproduction-v1/adapter"
```

Activate the serving environment and start vLLM using the command in the
guide. Keep it running, then in another terminal, from `scripts/`, load `.env`
as in step 1. The following function collects all checked-in test tasks with
25 coordinator and 25 worker steps:

```bash
collect_test() {
  ./swebench/bin/python collect_traces.py \
    --metadata-path ../data/metadata/metadata_test_final.csv \
    --coordinator-model "$2" --coordinator-base-url "${3:-}" \
    --condenser false --coordinator-steps 25 --worker-steps 25 \
    --max-response-tokens 8192 \
    --runs-dir "../data/reproduction/test_runs/$1" \
    --output-dir "../data/reproduction/test_collections/$1" --limit 0
}

collect_test qwen_v1 qwen-coordinator http://localhost:8001/v1
collect_test qwen_base qwen-base http://localhost:8001/v1
```

Stop vLLM, then from `qwen-serving/` in the serving terminal set the second
adapter and restart vLLM with the same serving command:

```bash
export ADAPTER_PATH="$(pwd)/../qwen-fine-tuning-dpo/training-runs/reproduction-v2/adapter"
```

Run the second adapter and the hosted coordinator baseline from the same
`scripts/` terminal where `collect_test` was defined:

```bash
collect_test qwen_v2 qwen-coordinator http://localhost:8001/v1
collect_test terra openai/gpt-6.1-terra-pro
```

Workers use `openai/gpt-6.1-terra-pro` in all four runs. The local endpoint
only changes the coordinator. Each run also produces SWE-bench evaluation
reports. Check each collection ledger and logs for failures before analysis.

### 5. Score and analyze the test runs

#### Score the existing Qwen test traces

To score all available traces from the existing Qwen base, final, and
filtered-final runs, run the following from the repository's `data/` directory.
These paths refer to `runs_test/qwen_base`, `runs_test/qwen_final`, and
`runs_test/qwen2b_filtered_final`, respectively. The run directories must
contain coordinator `steps/*.json` files; they may need to be restored or
collected first in a fresh checkout. For newly collected runs from step 4, use
the paths in the next example instead.

Load an OpenRouter API key with access to `openai/gpt-6-luna-decisions` before
running these commands. Each uncached trace makes a paid Decisions API call.
The filenames match the inputs expected by `trace_evaluation.ipynb`:

```bash
cd /path/to/research/data
set -a
source ../scripts/.env
set +a

../scripts/swebench/bin/python score_traces.py \
  --runs-dir runs_test/qwen_base \
  --output decision_scores/trace_scores.csv --limit 0

../scripts/swebench/bin/python score_traces.py \
  --runs-dir runs_test/qwen_final \
  --output decision_scores/trace_scores3.csv --limit 0

../scripts/swebench/bin/python score_traces.py \
  --runs-dir runs_test/qwen2b_filtered_final \
  --output decision_scores/trace_scores2.csv --limit 0
```

`--limit 0` considers all traces, but the scorer skips empty inputs and inputs
over 180,000 characters by default; use `--max-chars` to adjust the limit if
needed. Add `--dry-run` to preview without making API calls or writing CSVs.
Inspect the output CSVs' `status` and `error` columns for skipped or failed
traces. Scores are cached beside the CSVs, but rerunning overwrites the CSVs;
use a different output directory to preserve previous results. To plot these
scores, update `DATA_DIR` in `data/trace_evaluation.ipynb` to point to
`decision_scores/` and run the notebook. The notebook and some saved plots
label the filtered model as 3.75; its actual chosen-score cutoff was 3.5.

#### Score newly collected runs and analyze them

From `scripts/`, score each set of traces with the paid Decisions API and
summarize its SWE-bench reports:

```bash
for variant in qwen_v1 qwen_v2 qwen_base terra; do
  ./swebench/bin/python ../data/score_traces.py \
    --runs-dir "../data/reproduction/test_runs/$variant" \
    --output "../data/reproduction/trace_scores_$variant.csv" || break
  ./swebench/bin/python ../data/summarize_evaluations.py \
    "../data/reproduction/test_runs/$variant" || break
done
```

Inspect each score CSV's `status` and `error` columns; traces that are too
large or fail to score are not successful judgments. For trace and benchmark
plots, install `matplotlib`, create a manifest, and run the analysis:

```bash
uv pip install --python swebench/bin/python matplotlib
cat > ../data/reproduction/experiments.json <<'JSON'
[
  {"name": "Qwen v1", "trace_dir": "test_runs/qwen_v1", "include_training": true,
   "training_dir": "../../qwen-fine-tuning-dpo/training-runs/reproduction-v1"},
  {"name": "Qwen v2", "trace_dir": "test_runs/qwen_v2", "include_training": true,
   "training_dir": "../../qwen-fine-tuning-dpo/training-runs/reproduction-v2"},
  {"name": "Qwen base", "trace_dir": "test_runs/qwen_base", "include_training": false},
  {"name": "Terra", "trace_dir": "test_runs/terra", "include_training": false}
]
JSON
./swebench/bin/python ../data/analyze_experiments.py \
  ../data/reproduction/experiments.json \
  --output-dir ../data/reproduction/analysis
```

If using published adapters instead of training, set `include_training` to
`false` for those entries and remove their `training_dir` fields. Analysis
reads trace steps and benchmark reports, not the judge-score CSVs. For a plot
comparing judge scores, follow the notebook instructions in the
[serving guide](qwen-serving/README.md#8-score-the-traces-and-analyze-the-experiment)
and point the notebook at the generated score files. These scripts overwrite
their named CSVs and plots on reruns; use a new output directory to keep
previous results.
