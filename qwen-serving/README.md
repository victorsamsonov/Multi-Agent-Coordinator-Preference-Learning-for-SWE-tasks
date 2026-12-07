# Serve Qwen3.5-2B with a LoRA adapter

This guide downloads the base model from Hugging Face and serves it with a
locally trained coordinator adapter using vLLM. Run commands from the
`qwen-serving/` directory.

## 1. Create the environment

Requires `uv` and a working NVIDIA GPU driver. Verify GPU access:

```bash
nvidia-smi
```


Create a Python 3.12 environment if `.venv` does not already exist:

```bash
cd /path/to/research/qwen-serving
uv venv --python 3.12 --seed .venv
```

Activate it:

```bash
source .venv/bin/activate
```

## 2. Install dependencies

If this folder contains the exported requirements from the working serving environment:

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

Otherwise, install the serving packages:

```bash
uv pip install --python .venv/bin/python vllm bitsandbytes
```

Verify the installation and GPU access:

```bash
.venv/bin/vllm --version

.venv/bin/python -c \
  "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU detected')"
```

CUDA availability must be `True` before starting the server.

## 3. Download the base model

With `.venv` activated, download the model and tokenizer into the Hugging Face
cache:

```bash
hf download Qwen/Qwen3.5-2B
```

The serving command below uses the same model ID and Hugging Face cache.
Download requires network access and sufficient disk space. If access to the
model requires authentication, run `hf auth login` first. Use a compatible
base-model revision and tokenizer for the adapter; an adapter alone does not
contain the base weights.

## 4. Configure CUDA and FlashInfer

### Configure the CUDA compiler

Run these exports in the same terminal that will launch vLLM:

```bash
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"
export FLASHINFER_NVCC="$CUDA_HOME/bin/nvcc"
export MAX_JOBS=1
```

Verify the compiler exists:

```bash
"$FLASHINFER_NVCC" --version
```

These exports select an existing CUDA installation; they do not install
the CUDA Toolkit.

Check PyTorch's CUDA build and GPU access:

```bash
.venv/bin/python -c \
  "import torch; print('PyTorch:', torch.__version__); print('PyTorch CUDA:', torch.version.cuda); print('GPU available:', torch.cuda.is_available())"
```

### Install FlashInfer

Preserve the existing serving package versions as installation constraints:

```bash
uv pip freeze --python .venv/bin/python > serving-constraints.txt
```

Install FlashInfer and build helpers without upgrading pinned packages:

```bash
uv pip install \
  --python .venv/bin/python \
  --constraint serving-constraints.txt \
  flashinfer-python ninja packaging
```

### Verify the installation

```bash
.venv/bin/python -c \
  "import flashinfer; print('FlashInfer:', flashinfer.__version__)"

uv pip check --python .venv/bin/python
```

Keep the CUDA environment exports active when running the vLLM serving
command. Repeat them when opening a new terminal.

## 5. Serve the fine-tuned Qwen model

Set the absolute path to your DPO-trained LoRA adapter. For example, the
reference command used this path:

```bash
export ADAPTER_PATH="/home/vsamsonov/research/scripts/dpo_training/training_runs/pydicom-qlora-dpo-08/adapter"
```

That path is machine-specific and is not present in this checkout. Replace it
with your own adapter directory. For example, if you completed the toy training
run in [`qwen-fine-tuning-dpo/README.md`](../qwen-fine-tuning-dpo/README.md),
from `qwen-serving/` you can use:

```bash
export ADAPTER_PATH="$(pwd)/../qwen-fine-tuning-dpo/training-runs/toy-qwen2b/adapter"
```

Alternatively, download the final coordinator adapters trained during the
project. V1 uses the less-restrictive preference data, while v2 uses the
filtered dataset with a chosen-action quality score **above 3.5** and a score
margin above 0.75. Some saved figures label the v2 cutoff as 3.75; the actual
cutoff was 3.5. The preference datasets are
[`data/dpo_data_final/dpo_pairs/dpo_pairs.csv`](../data/dpo_data_final/dpo_pairs/dpo_pairs.csv)
and [`dpo_pairs_filtered.csv`](../data/dpo_data_final/dpo_pairs/dpo_pairs_filtered.csv),
respectively. `scored_actions.csv` in the same directory contains decision-model
scores and metadata for candidate actions. See the [full experiment guide](../README.md#full-experiment)
for details on filtering and the cutoff correction.

- [vicsonsam/qwen3.5-2b-coordinator-qlora-dpo-v1](https://huggingface.co/vicsonsam/qwen3.5-2b-coordinator-qlora-dpo-v1)
- [vicsonsam/qwen3.5-2b-coordinator-qlora-dpo-v2](https://huggingface.co/vicsonsam/qwen3.5-2b-coordinator-qlora-dpo-v2)

For example, to download v1 into the Hugging Face cache and set the adapter
path to the downloaded snapshot:

```bash
ADAPTER_PATH="$(hf download vicsonsam/qwen3.5-2b-coordinator-qlora-dpo-v1 --quiet)"
export ADAPTER_PATH
echo "$ADAPTER_PATH"
```

The path points to a snapshot under the Hugging Face cache, not the current
directory. This also works if you already downloaded the adapter with
`hf download` without `--local-dir`. Replace `v1` with `v2` in the download
command to use the other adapter. If the download fails, resolve the error
before continuing.

Alternatively, to place the files in a directory under `qwen-serving/`:

```bash
export ADAPTER_PATH="$(pwd)/adapters/qwen-coordinator-v1"
hf download vicsonsam/qwen3.5-2b-coordinator-qlora-dpo-v1 --local-dir "$ADAPTER_PATH"
```

Verify the adapter before serving:

```bash
ls "$ADAPTER_PATH/adapter_config.json" "$ADAPTER_PATH/adapter_model.safetensors"
```

The directory must contain `adapter_config.json` and
`adapter_model.safetensors`. This command assumes an adapter trained on
`Qwen/Qwen3.5-2B` with LoRA rank no greater than 16.

```bash
.venv/bin/vllm serve Qwen/Qwen3.5-2B \
  --served-model-name qwen-base \
  --enable-lora \
  --lora-modules "qwen-coordinator=$ADAPTER_PATH" \
  --max-lora-rank 16 \
  --host 0.0.0.0 \
  --port 8001 \
  --quantization bitsandbytes \
  --language-model-only \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --max-num-seqs 1 \
  --gpu-memory-utilization 0.85 \
  --enforce-eager \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
```

Keep this terminal running. Stop the server with `Ctrl+C`.
The 32,768-token limit, BF16 computation, and other settings above depend on
your GPU and vLLM installation; adjust them if the server runs out of memory.
`--host 0.0.0.0` exposes the server on all network interfaces. Use
`--host 127.0.0.1` instead if only local access is needed.

## 6. Verify the server

From another terminal:

```bash
curl --fail http://localhost:8001/v1/models
```

The response should include:

- `qwen-base`: the base model.
- `qwen-coordinator`: the model with the trained adapter.

Use `qwen-coordinator` as the coordinator model name.

Endpoint from the host:

```text
http://localhost:8001/v1
```

Endpoint from the task container, when Docker host routing is configured:

```text
http://host.docker.internal:8001/v1
```

Set `ADAPTER_PATH` again if opening a new terminal, then run the serving command.

Keep the CUDA environment exports active when running the vLLM serving
command. Repeat them when opening a new terminal.

## 7. Collect traces with the served coordinator

Keep vLLM running and open a second terminal. Complete the environment, Docker
image, and API-key setup in [`scripts/README.md`](../scripts/README.md#1-prepare-the-environment)
first if you haven't done so yet (if you are following the previous toy setup steps you do not need to worry about this). The coordinator runs on the host, so it can reach the server at
`localhost`; the task container does not need to connect to vLLM directly.
The coordinator uses `qwen-coordinator`, but workers still use the paid
OpenRouter model `openai/gpt-6.1-terra-pro`.

From the repository's `scripts/` directory, load your existing `.env` and run
one test task:

```bash
cd /path/to/research/scripts
set -a
source .env
set +a

./swebench/bin/python collect_traces.py \
  --metadata-path ../data/metadata/metadata_test_final.csv \
  --coordinator-model qwen-coordinator \
  --coordinator-base-url http://localhost:8001/v1 \
  --condenser false \
  --coordinator-steps 5 \
  --worker-steps 5 \
  --max-response-tokens 8192 \
  --runs-dir ../data/qwen_serving_example/runs \
  --output-dir ../data/qwen_serving_example/collection \
  --limit 1
```

Add `--dry-run` to preview the selected task; it does not contact vLLM or run
the task. Use `--instance-id ID` to select a task from the metadata, or change
`--limit` to `0` to run all pending tasks. Use a fresh runs and collection
directory for each model or experiment: the collector resumes from its ledger
and skips completed tasks. The collector also runs SWE-bench evaluation, which
can take substantial time and resources. Logs and the attempt ledger are in
`collection/`; trace steps and evaluation reports are under `runs/`.

**Container safety:** the task runner removes existing task containers with the
configured `CONTAINER_PREFIX` at startup. Do not run experiments concurrently
with the same prefix; set a unique prefix in the shell when needed.

## 8. Score the traces and analyze the experiment

After collection finishes and produces coordinator step JSON files, run these
commands from `scripts/`. The trace scorer uses the paid OpenRouter Decisions
API (`openai/gpt-6-luna-decisions` by default), so the API key must be loaded
in this terminal. The first command previews the inputs without making API
calls or writing scores; remove `--dry-run` to score them:

```bash
./swebench/bin/python ../data/score_traces.py \
  --runs-dir ../data/qwen_serving_example/runs \
  --output ../data/qwen_serving_example/trace_scores.csv \
  --dry-run

./swebench/bin/python ../data/score_traces.py \
  --runs-dir ../data/qwen_serving_example/runs \
  --output ../data/qwen_serving_example/trace_scores.csv
```

The CSV contains judge scores for delegation, tool use, recovery, and
verification, as well as applicability and context-sufficiency probabilities.
Inspect `status` and `error` for failed or skipped traces. The scorer skips
inputs over 180,000 characters by default; adjust `--max-chars` if needed.
It caches judge responses beside the output CSV, which is rewritten on reruns.
These synthetic judgments are separate from SWE-bench task resolution.

Summarize the SWE-bench reports generated during collection:

```bash
./swebench/bin/python ../data/summarize_evaluations.py \
  ../data/qwen_serving_example/runs
```

For trace metrics, resolution plots, and optional training-loss plots, install
the analysis dependency into the collection environment if needed:

```bash
uv pip install --python swebench/bin/python matplotlib
```

Create a manifest for this run. Paths in the manifest are relative to the
manifest file, not the current working directory. This example uses
`include_training: false` because the downloaded adapter does not include loss
CSVs. Use a fresh example directory if you want to preserve an existing manifest
or analysis output.

```bash
cat > ../data/qwen_serving_example/experiments.json <<'JSON'
[
  {
    "name": "Qwen coordinator v1",
    "trace_dir": "runs",
    "include_training": false
  }
]
JSON

./swebench/bin/python ../data/analyze_experiments.py \
  ../data/qwen_serving_example/experiments.json \
  --output-dir ../data/qwen_serving_example/analysis
```

The analysis writes `attempt_metrics.csv`, `experiment_summary.csv`,
`trace_comparison.png`, and `tasks_solved.png`. It reads benchmark reports
from the runs directory; it does **not** read the judge-score CSV. Add manifest
entries with distinct names and trace directories to compare experiments. To
include a loss plot, set `include_training` to `true` and add a `training_dir`
containing `training_loss.csv` and `validation_loss.csv`.

For a comparison of the judge scores themselves, use
[`data/trace_evaluation.ipynb`](../data/trace_evaluation.ipynb). It expects
three separately scored CSVs for base Qwen and the two DPO adapters; update
its `FILES` and `DATA_DIR` settings to match your outputs and ensure each has
scored traces. From `scripts/`, install the notebook dependencies if needed
and open it in Jupyter:

```bash
uv pip install --python swebench/bin/python pandas matplotlib notebook
./swebench/bin/jupyter notebook ../data/trace_evaluation.ipynb
```

Run the notebook cells after updating the input paths. It writes a plot to an
analysis directory; its scores are independent of the metrics produced by
`analyze_experiments.py`.
