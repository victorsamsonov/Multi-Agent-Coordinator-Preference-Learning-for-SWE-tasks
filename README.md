# Multi-Agent Coordiantor Preference learning for SWE tasks

I acknowledge using AI to help guide the implementation of this project.

## Toy experiment

Run a toy experiment first to familiarize yourself with the repository:

1. [Collect traces and generate DPO pairs](scripts/README.md).
2. [Train a toy Qwen DPO adapter (can skip and use QLoRA adapters I added to my hf repository)](qwen-fine-tuning-dpo/README.md).
3. [Serve a Qwen coordinator adapter](qwen-serving/README.md).

## Full experiment

The guides above cover the workflow components; the trace collection and
training examples are toy runs, not a complete full-experiment recipe.

While the class expects exact reproduction, this process is stochastic, so
identical results are not guaranteed or expected. Model sampling introduces variation,
and floating-point addition is not associative. Differences in operation order
or hardware can also change LLM outputs.
