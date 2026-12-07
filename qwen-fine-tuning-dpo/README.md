# Toy Qwen DPO training

This example trains a QLoRA adapter for `Qwen/Qwen3.5-2B` from the toy
preference pairs at `../data/toy_run/dpo_data/dpo_pairs/dpo_pairs.csv`. First
generate the CSV using the trace-processing workflow in
[`scripts/README.md`](../scripts/README.md). Run the commands below from
`qwen-fine-tuning-dpo/`.

For the full experiment, the stricter preference dataset used a chosen-action
quality score above **3.5** and a margin above 0.75. Some saved figure labels
say 3.75; see the [full experiment guide](../README.md#full-experiment)
for the correction and training commands.

## Requirements

- A CUDA GPU with BF16 support, sufficient VRAM and disk space, and a working
  NVIDIA driver. Training uses a 4-bit quantized base model and updates a LoRA
  adapter; it does not update worker models.
- `uv` and a Python environment with CUDA-compatible PyTorch, `transformers` with
  Qwen3.5 support, `peft`, `bitsandbytes`, `numpy`, and `safetensors`.
  The commands below use a `.dpo-venv-clean` environment; create it with `uv`
  or substitute a suitable environment on your machine. You can check imports
  with `./.dpo-venv-clean/bin/python environment_debugging.py`.
- Access to the Qwen model and tokenizer on Hugging Face, or an existing local
  cache. The trainer loads the pinned revision recorded in the CSV, so the
  model name and tokenizer/chat-template hashes must match its format contract.

For a new environment, create a Python 3.12 virtual environment with `uv`:

```bash
uv venv --python 3.12 .dpo-venv-clean
```

Install a PyTorch build appropriate for your CUDA setup using the
[PyTorch installation instructions](https://pytorch.org/get-started/locally/)
and `uv pip install --python .dpo-venv-clean/bin/python` with the selected
packages and index URL. Then install the remaining packages and check imports:

```bash
uv pip install --python .dpo-venv-clean/bin/python transformers peft bitsandbytes numpy safetensors
./.dpo-venv-clean/bin/python environment_debugging.py
```

The repository does not provide a complete cross-platform training lockfile;
package and CUDA compatibility depend on your machine.

## Prepare and train

First validate the CSV, tokenizer formatting, length cutoff, and
train/validation split without loading model weights or using a GPU:

```bash
./.dpo-venv-clean/bin/python dpo_training_script.py \
  --csv ../data/toy_run/dpo_data/dpo_pairs/dpo_pairs.csv \
  --output-dir training-runs/toy-qwen2b \
  --model Qwen/Qwen3.5-2B \
  --max-length 29000 \
  --max-steps 1 \
  --validation-count 0 \
  --prepare-only
```

The preparation step writes `training_manifest.json`. If it succeeds, start a
one-optimizer-step smoke run with the **same arguments**, without
`--prepare-only`:

```bash
./.dpo-venv-clean/bin/python dpo_training_script.py \
  --csv ../data/toy_run/dpo_data/dpo_pairs/dpo_pairs.csv \
  --output-dir training-runs/toy-qwen2b \
  --model Qwen/Qwen3.5-2B \
  --max-length 29000 \
  --max-steps 1 \
  --validation-count 0
```

`--max-steps 1` limits optimizer updates, not the initial reference-model
passes, which can still take time. These smoke-test commands use
`--validation-count 0` to train without holding out pairs. No validation loss
or best-validation checkpoint is produced; periodic and final checkpoints are
still saved. Disabling validation is useful for a tiny smoke test, but it does
not measure generalization and should not be used to select a model.

For a run with validation, omit `--validation-count` to hold out the default
16 pairs, or set it to a positive number in **both** commands. Validation
pairs must be shorter than 8,192 tokens, and their contexts are excluded from
training. Use a new output directory when changing the validation count. The
trainer skips ineligible or over-length pairs without truncating them; even
with validation disabled, at least one eligible training pair is required.

**Memory:** the 29,000-token cutoff allows long sequences and does not ensure
the run fits a particular GPU. The current toy CSV includes sequences over
26,000 tokens. A smaller cutoff reduces memory pressure but may leave too few
pairs or no training contexts; collect more diverse data if needed.

By default all training-eligible pairs are used, including the special
original-versus-worst pairs that may fail strict filters. Add `--strict-only`
to both commands to require `passes_strict_filters`; this changes the split
and may leave too little data. Use a new output directory when changing
settings or input data. With the same data, arguments, and package versions,
rerunning resumes the latest complete checkpoint automatically.

The output directory contains the manifest, training and validation loss CSVs
(the validation CSV has only a header when validation is disabled),
checkpoints, and, on completion, the final LoRA adapter in `adapter/`. To run
beyond the smoke test, choose a new output directory and increase
`--max-steps` or omit it to train for the default one epoch.
