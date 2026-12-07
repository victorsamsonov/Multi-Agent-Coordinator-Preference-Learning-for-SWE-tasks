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

Alternatively, download a coordinator adapter from Hugging Face:

- [vicsonsam/qwen3.5-2b-coordinator-qlora-dpo-v1](https://huggingface.co/vicsonsam/qwen3.5-2b-coordinator-qlora-dpo-v1)
- [vicsonsam/qwen3.5-2b-coordinator-qlora-dpo-v2](https://huggingface.co/vicsonsam/qwen3.5-2b-coordinator-qlora-dpo-v2)

For example, to download v1 and use it for serving:

```bash
export ADAPTER_PATH="$(pwd)/adapters/qwen-coordinator-v1"
hf download vicsonsam/qwen3.5-2b-coordinator-qlora-dpo-v1 --local-dir "$ADAPTER_PATH"
```

Replace `v1` with `v2` in both lines to use the other adapter.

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
