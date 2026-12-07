"""Single-GPU Qwen3.5 QLoRA DPO with validation and automatic resume."""

import argparse
from collections import Counter
import copy
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import uuid


CHECKPOINT_EVERY = 10
VALIDATION_COUNT = 16
VALIDATION_MAX_LENGTH = 8192


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def save_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def yes(value):
    return str(value).strip().lower() in {"true", "1", "yes"}


def read_rows(path, strict_only):
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

    required = {
        "prompt",
        "chosen",
        "rejected",
        "format_metadata_json",
        "training_eligible",
        "prompt_json",
        "tools_json",
        "chosen_json",
        "rejected_json",
    }

    rows = []
    skipped = Counter()

    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"CSV requires {sorted(required)}")

        for number, row in enumerate(reader, 2):
            if not yes(row["training_eligible"]) or row.get("format_error"):
                skipped["not_training_eligible"] += 1
                continue

            if strict_only and not yes(row.get("passes_strict_filters")):
                skipped["strict_filter"] += 1
                continue

            if any(not row[key] for key in ("prompt", "chosen", "rejected")):
                raise ValueError(f"CSV row {number}: missing training text")

            row["_row_number"] = number
            row["_contract"] = json.loads(row["format_metadata_json"])
            rows.append(row)

    if not rows:
        raise ValueError(f"No eligible pairs remain: {dict(skipped)}")

    return rows, skipped


def messages_for_qwen(messages):
    result = copy.deepcopy(messages)

    for message in result:
        for call in message.get("tool_calls") or []:
            function = call.get("function", call)
            arguments = function.get("arguments", {})

            if isinstance(arguments, str):
                arguments = json.loads(arguments)

            if not isinstance(arguments, dict):
                raise ValueError("Tool-call arguments must encode an object")

            function["arguments"] = arguments

    return result


# Format and tokenize each prompt with both completions before checking the length limit.
def prepare_pairs(rows, tokenizer, max_length, skipped):
    template = tokenizer.get_chat_template()
    template_hash = hashlib.sha256(template.encode()).hexdigest()
    backend_hash = hashlib.sha256(
        tokenizer.backend_tokenizer.to_str().encode()
    ).hexdigest()

    pairs = []
    seen = set()

    for number, row in enumerate(rows, 1):
        contract = row["_contract"]

        for key, actual in (
            ("chat_template_sha256", template_hash),
            ("tokenizer_sha256", backend_hash),
        ):
            if contract.get(key) != actual:
                raise ValueError(
                    f"Row {row['_row_number']}: "
                    f"{key} differs from the CSV contract"
                )

        if contract.get("add_special_tokens_when_encoding_text") is not False:
            raise ValueError(
                "Expected add_special_tokens_when_encoding_text=false"
            )

        tools = json.loads(row["tools_json"])
        messages = json.loads(row["prompt_json"])
        thinking = contract["enable_thinking"]

        def render(value, generation):
            return tokenizer.apply_chat_template(
                messages_for_qwen(value),
                tools=tools,
                chat_template=template,
                tokenize=False,
                add_generation_prompt=generation,
                enable_thinking=thinking,
            )

        prompt = row["prompt"]

        if render(messages, True) != prompt:
            raise ValueError(
                f"Row {row['_row_number']}: stored prompt differs from "
                "template rendering. Check line endings and tool order."
            )

        prompt_ids = tokenizer.encode(
            prompt,
            add_special_tokens=False,
        )

        pair = {
            "example_id": row.get("example_id", ""),
            "csv_row": row["_row_number"],
            "prompt_ids": prompt_ids,
        }

        for side in ("chosen", "rejected"):
            completion = row[side]
            structured = json.loads(row[side + "_json"])

            if render(messages + structured, False) != prompt + completion:
                raise ValueError(
                    f"Row {row['_row_number']}: "
                    f"{side} text differs from structured rendering"
                )

            ids = tokenizer.encode(
                completion,
                add_special_tokens=False,
            )
            combined_ids = tokenizer.encode(
                prompt + completion,
                add_special_tokens=False,
            )

            if prompt_ids + ids != combined_ids:
                raise ValueError(
                    f"Row {row['_row_number']}: "
                    f"token boundary mismatch for {side}"
                )

            if not prompt_ids or not ids:
                raise ValueError("Empty prompt or completion tokens")

            pair[side + "_ids"] = ids

        length = len(prompt_ids) + max(
            len(pair["chosen_ids"]),
            len(pair["rejected_ids"]),
        )

        if length > max_length:
            skipped["over_max_length"] += 1
            continue

        signature = hashlib.sha256(
            json.dumps(
                [
                    prompt_ids,
                    pair["chosen_ids"],
                    pair["rejected_ids"],
                ],
                separators=(",", ":"),
            ).encode()
        ).hexdigest()

        if signature in seen:
            skipped["identical_pair"] += 1
            continue

        seen.add(signature)

        pair["context_hash"] = hashlib.sha256(
            json.dumps(prompt_ids).encode()
        ).hexdigest()
        pair["sequence_length"] = length
        pairs.append(pair)

        if number % 25 == 0:
            log(f"Validated {number}/{len(rows)} CSV rows")

    if not pairs:
        raise ValueError(
            f"No pairs fit --max-length {max_length}; "
            f"skipped={dict(skipped)}"
        )

    return pairs


def split_pairs(pairs, seed, validation_count=VALIDATION_COUNT):
    # Choose validation pairs from shorter sequences so repeated validation costs less.
    eligible = [
        pair
        for pair in pairs
        if pair["sequence_length"] < VALIDATION_MAX_LENGTH
    ]

    if validation_count < 0:
        raise ValueError("Validation count must be nonnegative.")

    if len(eligible) < validation_count:
        raise ValueError(
            f"Need at least {validation_count} pairs with each full sequence "
            f"<{VALIDATION_MAX_LENGTH} tokens; found {len(eligible)}."
        )

    validation = random.Random(seed).sample(
        eligible,
        validation_count,
    )

    # Other comparisons for the same validation prompts must also
    # stay out of training.
    held_contexts = {
        pair["context_hash"]
        for pair in validation
    }

    training = [
        pair
        for pair in pairs
        if pair["context_hash"] not in held_contexts
    ]

    if not training:
        raise ValueError(
            "No training pairs remain after holding out "
            "validation contexts."
        )

    return training, validation


def find_latest_checkpoint(output_dir):
    candidates = []

    for path in output_dir.glob("checkpoint-*"):
        required = [
            "COMPLETE",
            "checkpoint.json",
            "training_state.pt",
            "adapter/adapter_model.safetensors",
            "adapter/adapter_config.json",
        ]

        if not all((path / name).is_file() for name in required):
            continue

        metadata = json.loads(
            (path / "checkpoint.json").read_text()
        )

        candidates.append(
            (
                metadata["step"],
                metadata["saved_at_ns"],
                str(path),
            )
        )

    return Path(max(candidates)[2]) if candidates else None


TRAIN_FIELDS = [
    "step",
    "epoch",
    "pairs",
    "loss",
    "preference_accuracy",
    "reward_margin",
    "gradient_norm",
    "step_seconds",
    "peak_vram_gb",
]

PAIR_FIELDS = [
    "step",
    "epoch",
    "csv_row",
    "loss",
    "reward_margin",
]

VAL_FIELDS = [
    "step",
    "epoch",
    "pairs",
    "loss",
    "preference_accuracy",
    "seconds",
]


def append_csv(path, fields, row):
    """Write and flush one row without keeping a writer around the loop."""
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)

        if file.tell() == 0:
            writer.writeheader()

        writer.writerow(row)
        file.flush()
        os.fsync(file.fileno())


def reset_csv(path, fields, rows):
    """Restore logs to exactly the history saved in the checkpoint."""
    temporary = path.with_name(path.name + ".tmp")

    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        file.flush()
        os.fsync(file.fileno())

    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=4,
    )
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--validation-count",
        type=int,
        default=VALIDATION_COUNT,
        help="Number of held-out validation pairs; 0 disables validation.",
    )
    parser.add_argument("--strict-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    if min(
        args.max_length,
        args.epochs,
        args.gradient_accumulation_steps,
        args.lora_r,
        args.lora_alpha,
    ) < 1:
        parser.error(
            "Lengths, epochs, accumulation and LoRA dimensions "
            "must be positive."
        )

    if (
        args.max_steps < 0
        or args.beta <= 0
        or args.learning_rate <= 0
    ):
        parser.error("Invalid optimization settings.")

    if args.validation_count < 0:
        parser.error("--validation-count must be nonnegative.")

    out = args.output_dir
    manifest_path = out / "training_manifest.json"

    previous = (
        json.loads(manifest_path.read_text())
        if manifest_path.exists()
        else None
    )

    if previous is None and out.exists() and any(out.iterdir()):
        raise ValueError(
            "Output directory is not empty and has no manifest."
        )

    rows, skipped = read_rows(args.csv, args.strict_only)
    contracts = [row["_contract"] for row in rows]
    revisions = {
        contract.get("resolved_revision")
        for contract in contracts
    }

    if len(revisions) != 1 or None in revisions:
        raise ValueError(
            "CSV must contain one pinned model/tokenizer revision."
        )

    revision = revisions.pop()

    if any(
        contract.get("tokenizer_model") != args.model
        for contract in contracts
    ):
        raise ValueError(
            "--model must match tokenizer_model in the CSV."
        )

    experiment = {
        "script_version": 2,
        "input_sha256": hashlib.sha256(
            args.csv.read_bytes()
        ).hexdigest(),
        "model_revision": revision,
        **{
            key: value
            for key, value in vars(args).items()
            if key not in {
                "csv",
                "output_dir",
                "prepare_only",
            }
        },
        "checkpoint_every": CHECKPOINT_EVERY,
        "validation_max_length_exclusive": VALIDATION_MAX_LENGTH,
    }

    if previous and previous.get("experiment") != experiment:
        raise ValueError(
            "Experiment settings differ. Older checkpoints have no "
            "held-out validation split; use a NEW output directory "
            "for this version. Subsequent runs with the same "
            "directory and arguments resume automatically."
        )

    import transformers
    from transformers import AutoTokenizer

    log("Loading tokenizer and validating CSV formatting")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=revision,
        trust_remote_code=False,
    )

    pairs = prepare_pairs(
        rows,
        tokenizer,
        args.max_length,
        skipped,
    )
    training, validation = split_pairs(pairs, args.seed, args.validation_count)

    split = {
        "training_rows": [
            pair["csv_row"]
            for pair in training
        ],
        "validation_rows": [
            pair["csv_row"]
            for pair in validation
        ],
    }

    if previous and previous.get("split") != split:
        raise ValueError(
            "Prepared training/validation split differs "
            "from existing run."
        )

    out.mkdir(parents=True, exist_ok=True)

    manifest = previous or {
        "experiment": experiment,
        "format_contract": contracts[0],
        "split": split,
        "pairs_prepared": len(pairs),
        "pairs_training": len(training),
        "pairs_validation": len(validation),
        "additional_comparisons_held_out": (
            len(pairs) - len(training) - len(validation)
        ),
        "skipped": dict(skipped),
        "status": "prepared",
        "loss": (
            "sigmoid DPO; summed completion log-probabilities; "
            "uniform pair weighting"
        ),
        "reference": (
            "frozen quantized base with adapters disabled"
        ),
        "checkpoint_selection": (
            "lowest held-out validation loss"
            if validation else "periodic and final checkpoints; validation disabled"
        ),
    }

    save_json(manifest_path, manifest)

    log(
        f"Prepared {len(pairs)} pairs: "
        f"train={len(training)}, "
        f"validation={len(validation)}"
    )
    log(
        f"Validation CSV rows: {split['validation_rows']}; "
        "shared contexts excluded from training"
    )

    for name, lengths in (
        (
            "Prompt",
            [len(pair["prompt_ids"]) for pair in pairs],
        ),
        (
            "Chosen",
            [len(pair["chosen_ids"]) for pair in pairs],
        ),
        (
            "Rejected",
            [len(pair["rejected_ids"]) for pair in pairs],
        ),
        (
            "Full sequence",
            [pair["sequence_length"] for pair in pairs],
        ),
    ):
        log(
            f"{name} tokens: "
            f"min={min(lengths)}, max={max(lengths)}"
        )

    if args.prepare_only:
        return

    checkpoint = find_latest_checkpoint(out)

    log(
        f"Resuming {checkpoint}"
        if checkpoint
        else "Starting at optimizer step 0"
    )

    import numpy as np
    import torch
    import torch.nn.functional as F

    from peft import (
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
        set_peft_model_state_dict,
    )
    from safetensors.torch import load_file
    from transformers import (
        AutoConfig,
        BitsAndBytesConfig,
        Qwen3_5ForCausalLM,
        set_seed,
    )

    if (
        not torch.cuda.is_available()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(
            "CUDA GPU with BF16 support is required."
        )

    set_seed(args.seed)
    torch.cuda.set_device(0)

    packages = {
        name: version(name)
        for name in (
            "torch",
            "transformers",
            "peft",
            "bitsandbytes",
        )
    }

    if checkpoint and manifest.get("package_versions") != packages:
        raise ValueError(
            "Package versions changed; "
            "restore the original environment."
        )

    manifest["package_versions"] = packages
    save_json(manifest_path, manifest)

    log(
        "Loading quantized model on "
        f"{torch.cuda.get_device_name(0)}"
    )

    config = AutoConfig.from_pretrained(
        args.model,
        revision=revision,
    ).get_text_config()

    base, loading = Qwen3_5ForCausalLM.from_pretrained(
        args.model,
        revision=revision,
        config=config,
        key_mapping={
            r"^model\.language_model\.": "model.",
        },
        quantization_config=BitsAndBytesConfig(
            # Store the frozen base weights in 4 bits to make room for adapter training.
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        output_loading_info=True,
    )

    if loading.get("missing_keys") or loading.get("mismatched_keys"):
        raise RuntimeError(
            f"Incomplete text-model loading: {loading}"
        )

    base.config.use_cache = False

    base = prepare_model_for_kbit_training(
        base,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False,
        },
    )

    for module in (
        base.get_input_embeddings(),
        base.get_output_embeddings(),
    ):
        if module is not None and not getattr(
            module,
            "is_loaded_in_4bit",
            False,
        ):
            for parameter in module.parameters():
                if (
                    not parameter.requires_grad
                    and parameter.dtype == torch.float32
                ):
                    parameter.data = parameter.data.to(
                        torch.bfloat16
                    )

    model = get_peft_model(
        base,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        ),
    )

    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0

    model.print_trainable_parameters()

    def gpu_memory():
        free, total = torch.cuda.mem_get_info()

        return (
            f"allocated="
            f"{torch.cuda.memory_allocated() / 1024**3:.2f} GiB, "
            f"reserved="
            f"{torch.cuda.memory_reserved() / 1024**3:.2f} GiB, "
            f"free={free / 1024**3:.2f}/"
            f"{total / 1024**3:.2f} GiB"
        )

    # Score only the completion tokens. The prompt provides context but does not contribute to the sum.
    def sequence_logp(pair, side, label):
        completion = pair[side + "_ids"]

        ids = torch.tensor(
            [pair["prompt_ids"] + completion[:-1]],
            dtype=torch.long,
            device="cuda:0",
        )
        targets = torch.tensor(
            completion,
            dtype=torch.long,
            device="cuda:0",
        )

        log(
            f"{label}: forward START "
            f"({ids.shape[1]} tokens) | {gpu_memory()}"
        )
        started = time.perf_counter()

        logits = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
            logits_to_keep=len(completion),
        ).logits

        logp = -F.cross_entropy(
            logits[0].float(),
            targets,
            reduction="sum",
        )

        torch.cuda.synchronize()

        log(
            f"{label}: forward/logp DONE "
            f"({time.perf_counter() - started:.1f}s)"
        )

        return logp

    # Cache the fixed reference margins so a resumed run can skip the base-model passes.
    reference_path = out / "reference_logps.json"

    if reference_path.exists():
        saved = json.loads(reference_path.read_text())

        if len(saved) != len(pairs) or any(
            item["csv_row"] != pair["csv_row"]
            for item, pair in zip(saved, pairs)
        ):
            raise ValueError(
                "Reference cache does not match prepared pairs."
            )

        for item, pair in zip(saved, pairs):
            pair["reference_margin"] = float(
                item["reference_margin"]
            )

            if not math.isfinite(pair["reference_margin"]):
                raise ValueError(
                    "Non-finite reference margin."
                )

        log(
            "Loaded reference cache; "
            "reference forwards skipped"
        )

    else:
        if checkpoint:
            raise ValueError(
                "Checkpoint exists but reference cache is missing."
            )

        model.eval()
        cache = {}

        # Disabling LoRA temporarily gives the frozen base-model reference without loading another model.
        with model.disable_adapter(), torch.no_grad():
            for number, pair in enumerate(pairs, 1):
                values = []

                for side in ("chosen", "rejected"):
                    key = (
                        tuple(pair["prompt_ids"]),
                        tuple(pair[side + "_ids"]),
                    )

                    if key not in cache:
                        cache[key] = sequence_logp(
                            pair,
                            side,
                            (
                                f"Reference "
                                f"{number}/{len(pairs)} {side}"
                            ),
                        ).item()

                    values.append(cache[key])

                pair["reference_margin"] = (
                    values[0] - values[1]
                )

                if not math.isfinite(
                    pair["reference_margin"]
                ):
                    raise RuntimeError(
                        "Non-finite reference margin."
                    )

                log(
                    f"Reference log-probabilities "
                    f"{number}/{len(pairs)} DONE"
                )

        save_json(
            reference_path,
            [
                {
                    "csv_row": pair["csv_row"],
                    "reference_margin": (
                        pair["reference_margin"]
                    ),
                }
                for pair in pairs
            ],
        )

        del cache

    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.learning_rate,
        weight_decay=0.0,
    )

    histories = {
        "training": [],
        "training_pairs": [],
        "validation": [],
    }

    logs = {
        "training": (
            out / "training_loss.csv",
            TRAIN_FIELDS,
        ),
        "training_pairs": (
            out / "training_pair_losses.csv",
            PAIR_FIELDS,
        ),
        "validation": (
            out / "validation_loss.csv",
            VAL_FIELDS,
        ),
    }

    rng = random.Random(args.seed)
    step = 0
    current_epoch = 1
    next_start = 0
    order = None
    best_validation_loss = float("inf") if validation else None

    total_steps = (
        math.ceil(
            len(training)
            / args.gradient_accumulation_steps
        )
        * args.epochs
    )

    if args.max_steps:
        total_steps = min(
            total_steps,
            args.max_steps,
        )

    if checkpoint:
        adapter_state = load_file(
            str(
                checkpoint
                / "adapter"
                / "adapter_model.safetensors"
            ),
            device="cpu",
        )

        result = set_peft_model_state_dict(
            model,
            adapter_state,
        )

        if (
            any(
                "lora_" in key
                for key in result.missing_keys
            )
            or result.unexpected_keys
        ):
            raise RuntimeError(
                f"Adapter restore mismatch: {result}"
            )

        del adapter_state

        # Load only checkpoints you created and trust.
        state = torch.load(
            checkpoint / "training_state.pt",
            map_location="cpu",
            weights_only=False,
        )

        if (
            state["experiment"] != experiment
            or state["split"] != split
        ):
            raise ValueError(
                "Checkpoint settings or data split do not match."
            )

        optimizer.load_state_dict(
            state["optimizer"]
        )

        histories = state["histories"]
        step = state["step"]
        current_epoch = state["epoch"]
        order = state["order"]
        next_start = state["next_start"]
        best_validation_loss = (
            state["best_validation_loss"]
        )

        if (
            sorted(order)
            != list(range(len(training)))
            or not 0 <= next_start <= len(order)
            or len(histories["training"]) != step
        ):
            raise ValueError(
                "Invalid checkpoint data position."
            )

        rng.setstate(
            state["shuffle_rng_state"]
        )
        random.setstate(
            state["python_rng_state"]
        )
        np.random.set_state(
            state["numpy_rng_state"]
        )
        torch.set_rng_state(
            state["torch_rng_state"]
        )
        torch.cuda.set_rng_state_all(
            state["cuda_rng_states"]
        )

        del state

        log(
            f"Restored step {step}/{total_steps}, "
            f"epoch {current_epoch}, "
            f"offset {next_start}"
        )

    # Updates after the restored checkpoint must be replayed.
    # Restore CSVs to the checkpoint's exact loss history.
    for name, (path, fields) in logs.items():
        reset_csv(
            path,
            fields,
            histories[name],
        )

    def record(name, row):
        histories[name].append(row)
        path, fields = logs[name]
        append_csv(path, fields, row)

    def to_cpu(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu()

        if isinstance(value, dict):
            return {
                key: to_cpu(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):
            return type(value)(
                to_cpu(item)
                for item in value
            )

        return value

    # Save the adapter and training state together so the run can resume at this step.
    def save_checkpoint(name):
        destination = out / name
        temporary = out / (
            f".{name}.{uuid.uuid4().hex}.tmp"
        )
        temporary.mkdir()

        log(
            f"Saving {name} "
            f"at optimizer step {step}"
        )

        try:
            model.save_pretrained(
                temporary / "adapter",
                safe_serialization=True,
            )
            tokenizer.save_pretrained(
                temporary / "adapter"
            )

            state = {
                "experiment": experiment,
                "split": split,
                "step": step,
                "epoch": current_epoch,
                "order": order,
                "next_start": next_start,
                "best_validation_loss": (
                    best_validation_loss
                ),
                "optimizer": to_cpu(
                    optimizer.state_dict()
                ),
                "histories": histories,
                "shuffle_rng_state": (
                    rng.getstate()
                ),
                "python_rng_state": (
                    random.getstate()
                ),
                "numpy_rng_state": (
                    np.random.get_state()
                ),
                "torch_rng_state": (
                    torch.get_rng_state()
                ),
                "cuda_rng_states": (
                    torch.cuda.get_rng_state_all()
                ),
            }

            torch.save(
                state,
                temporary / "training_state.pt",
            )
            del state

            save_json(
                temporary / "checkpoint.json",
                {
                    "step": step,
                    "epoch": current_epoch,
                    "next_start": next_start,
                    "best_validation_loss": (
                        best_validation_loss
                    ),
                    "saved_at_ns": time.time_ns(),
                    "validation_loss": (
                        histories["validation"][-1]["loss"]
                        if histories["validation"] else None
                    ),
                },
            )
            save_json(
                temporary / "training_manifest.json",
                manifest,
            )

            (temporary / "COMPLETE").write_text(
                "complete\n"
            )

            backup = destination.with_name(
                destination.name + ".previous"
            )

            if destination.exists():
                if backup.exists():
                    shutil.rmtree(backup)

                os.replace(destination, backup)

            os.replace(temporary, destination)

            if backup.exists():
                shutil.rmtree(backup)

        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

        log(f"Saved {destination}")

    # Measure held-out loss and use it to decide whether to replace the best checkpoint.
    def validate_and_checkpoint(final=False):
        nonlocal best_validation_loss

        if not validation:
            manifest.update(optimizer_steps=step, best_validation_loss=None)
            save_checkpoint(
                "checkpoint-final" if final else f"checkpoint-{step:06d}"
            )
            save_json(manifest_path, manifest)
            return

        # Avoid repeating validation when the current step
        # already has a saved validation result.
        if (
            histories["validation"]
            and histories["validation"][-1]["step"] == step
        ):
            if final:
                save_checkpoint("checkpoint-final")
            return

        log(
            f"Validation START "
            f"at optimizer step {step}"
        )

        started = time.perf_counter()
        losses = []
        margins = []

        model.eval()

        try:
            with torch.no_grad():
                for number, pair in enumerate(
                    validation,
                    1,
                ):
                    chosen = sequence_logp(
                        pair,
                        "chosen",
                        f"Validation {number}/4 chosen",
                    ).item()

                    rejected = sequence_logp(
                        pair,
                        "rejected",
                        f"Validation {number}/4 rejected",
                    ).item()

                    margin = args.beta * (
                        chosen
                        - rejected
                        - pair["reference_margin"]
                    )

                    # Numerically stable -log(sigmoid(margin)).
                    loss = (
                        max(-margin, 0.0)
                        + math.log1p(
                            math.exp(-abs(margin))
                        )
                    )

                    if not math.isfinite(loss):
                        raise RuntimeError(
                            "Non-finite validation loss."
                        )

                    losses.append(loss)
                    margins.append(margin)

                    log(
                        f"Validation row {pair['csv_row']}: "
                        f"loss={loss:.6f}"
                    )

        finally:
            model.train()

        row = {
            "step": step,
            "epoch": current_epoch,
            "pairs": len(validation),
            "loss": sum(losses) / len(losses),
            "preference_accuracy": (
                sum(margin > 0 for margin in margins)
                / len(margins)
            ),
            "seconds": (
                time.perf_counter() - started
            ),
        }

        record("validation", row)
        log(
            f"Validation DONE: {json.dumps(row)}"
        )

        improved = (
            row["loss"] < best_validation_loss
        )

        if improved:
            best_validation_loss = row["loss"]

        manifest.update(
            optimizer_steps=step,
            best_validation_loss=best_validation_loss,
        )

        # Validation is completed and written before saving.
        if improved:
            save_checkpoint("checkpoint-best")

        save_checkpoint(
            "checkpoint-final"
            if final
            else f"checkpoint-{step:06d}"
        )

        save_json(manifest_path, manifest)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    manifest["status"] = "training"
    save_json(manifest_path, manifest)

    log(
        f"Training START: "
        f"target={total_steps} optimizer steps"
    )

    while (
        current_epoch <= args.epochs
        and step < total_steps
    ):
        if order is None:
            order = list(range(len(training)))
            rng.shuffle(order)
            next_start = 0

        if next_start >= len(order):
            current_epoch += 1
            order = None
            continue

        group = order[
            next_start:
            next_start + args.gradient_accumulation_steps
        ]

        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()

        losses = []
        margins = []

        log(
            f"Step {step + 1}/{total_steps} START: "
            f"{len(group)} pairs"
        )

        for position, index in enumerate(group, 1):
            pair = training[index]

            label = (
                f"Step {step + 1}, "
                f"pair {position}/{len(group)}, "
                f"CSV row {pair['csv_row']}"
            )

            with torch.no_grad():
                chosen = sequence_logp(
                    pair,
                    "chosen",
                    label + " chosen margin",
                ).item()

                rejected = sequence_logp(
                    pair,
                    "rejected",
                    label + " rejected margin",
                ).item()

            # Subtract the base model’s chosen-minus-rejected margin from the current model’s margin.
            margin = torch.tensor(
                chosen
                - rejected
                - pair["reference_margin"],
                device="cuda:0",
                requires_grad=True,
            )

            loss = -F.logsigmoid(
                args.beta * margin
            )

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    "Non-finite training loss."
                )

            # Differentiate the loss with respect to the scalar margin once. Reuse this derivative in both passes below.
            coefficient = torch.autograd.grad(
                loss,
                margin,
            )[0].detach()

            loss_value = loss.item()
            reward_margin = (
                args.beta * margin.detach().item()
            )

            # Keep only one branch's graph in GPU memory.
            # Accumulation retains gradients, not previous graphs.
            for side, sign in (
                ("chosen", 1.0),
                ("rejected", -1.0),
            ):
                logp = sequence_logp(
                    pair,
                    side,
                    label + f" {side} gradient",
                )

                log(
                    f"{label}: {side} backward START "
                    f"| {gpu_memory()}"
                )

                (
                    sign
                    * coefficient
                    * logp
                    / len(group)
                ).backward()

                torch.cuda.synchronize()
                del logp

                log(
                    f"{label}: {side} backward DONE "
                    f"| {gpu_memory()}"
                )

            record(
                "training_pairs",
                {
                    "step": step + 1,
                    "epoch": current_epoch,
                    "csv_row": pair["csv_row"],
                    "loss": loss_value,
                    "reward_margin": reward_margin,
                },
            )

            losses.append(loss_value)
            margins.append(reward_margin)

            del margin, loss, coefficient

        gradient_norm = (
            torch.nn.utils.clip_grad_norm_(
                parameters,
                1.0,
                error_if_nonfinite=True,
            ).item()
        )

        log(
            f"Step {step + 1}: "
            "optimizer update START"
        )

        # Apply one update after accumulating gradients from every pair in this group.
        optimizer.step()
        torch.cuda.synchronize()
        optimizer.zero_grad(set_to_none=True)

        step += 1
        next_start += len(group)

        row = {
            "step": step,
            "epoch": current_epoch,
            "pairs": len(group),
            "loss": sum(losses) / len(losses),
            "preference_accuracy": (
                sum(margin > 0 for margin in margins)
                / len(margins)
            ),
            "reward_margin": (
                sum(margins) / len(margins)
            ),
            "gradient_norm": gradient_norm,
            "step_seconds": (
                time.perf_counter() - started
            ),
            "peak_vram_gb": (
                torch.cuda.max_memory_allocated()
                / 1024**3
            ),
        }

        record("training", row)

        log(
            f"STEP COMPLETE: {json.dumps(row)}"
        )

        if step % CHECKPOINT_EVERY == 0:
            validate_and_checkpoint()

    # Also validate/save when training ends between multiples of five.
    validate_and_checkpoint(final=True)

    adapter = out / "adapter"

    model.save_pretrained(
        adapter,
        safe_serialization=True,
    )
    tokenizer.save_pretrained(adapter)

    manifest.update(
        status="completed",
        optimizer_steps=step,
        best_validation_loss=best_validation_loss,
        adapter_path=str(adapter),
        latest_checkpoint=str(
            out / "checkpoint-final"
        ),
    )

    save_json(manifest_path, manifest)

    log(
        f"Training complete. Adapter: {adapter}"
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log(
            "Interrupted. Rerun with the same arguments "
            "to resume the latest COMPLETE checkpoint."
        )
        raise SystemExit(130)
