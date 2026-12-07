#!/usr/bin/env python3
"""Readable coordinator trace recording and run-to-CSV export."""

import argparse
import copy
import csv
import json
import os
from pathlib import Path
import re
import sys
from threading import Lock
import uuid


# Remove known API keys before saving the SDK log or reporting a capture error.
def redact_config_secrets(text, config):
    for name in (
        "model_api_key",
        "server_api_key",
        "coordinator_api_key",
    ):
        secret = config.get(name)
        if secret and secret != "local":
            text = text.replace(secret, "[REDACTED]")
    return text


# Write to a temporary file first so an interrupted write does not leave half a JSON file at the final path.
def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{uuid.uuid4().hex}.tmp"
    )

    try:
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(
                value, file, ensure_ascii=False, indent=2
            )
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())

        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def readable_content(content):
    """Preserve task data without recursively deleting field names."""
    if content is None:
        return ""

    if isinstance(content, list) and all(
        isinstance(block, dict)
        and block.get("type") in {
            "text", "input_text", "output_text"
        }
        for block in content
    ):
        return "".join(
            block.get("text", "") for block in content
        )

    return copy.deepcopy(content)


def readable_call(call):
    function = call.get("function") or call
    arguments = copy.deepcopy(
        function.get("arguments", {})
    )

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            # Keep malformed arguments exactly as returned.
            pass

    return {
        "id": call.get("call_id") or call.get("id"),
        "name": function.get("name"),
        "arguments": arguments,
    }


def readable_reasoning(value):
    """Filter encrypted payloads only inside provider reasoning fields."""
    result = copy.deepcopy(value)

    if isinstance(result, dict):
        if "encrypted_content" in result:
            encrypted = result.pop("encrypted_content")
            result["encrypted_content_present"] = bool(encrypted)

    elif isinstance(result, list):
        result = [
            readable_reasoning(item) for item in result
        ]

    return result


# Convert both provider API formats into the same trace format so the rest of the file can handle them alike.
def normalize_messages(items, responses_api=False):
    messages = []
    reasoning = []

    if isinstance(items, str):
        items = [{
            "role": "user",
            "content": items,
        }]

    for item in items:
        kind = item.get("type")

        if responses_api and kind == "reasoning":
            reasoning.append({
                "before_message": len(messages) + 1,
                "provider_field": "reasoning",
                "value": readable_reasoning(item),
            })
            continue

        if responses_api and kind == "function_call":
            if (
                not messages
                or messages[-1]["role"] != "assistant"
            ):
                messages.append({
                    "role": "assistant",
                    "content": "",
                })

            messages[-1].setdefault(
                "tool_calls", []
            ).append(readable_call(item))
            continue

        if responses_api and kind == "function_call_output":
            messages.append({
                "role": "tool",
                "tool_call_id": item.get("call_id"),
                "content": readable_content(
                    item.get("output")
                ),
            })
            continue

        if "role" not in item and kind != "message":
            messages.append({
                "role": "provider_item",
                "content": copy.deepcopy(item),
            })
            continue

        for key in (
            "reasoning_content",
            "thinking_blocks",
            "responses_reasoning_item",
        ):
            if item.get(key) is not None:
                reasoning.append({
                    "before_message": len(messages) + 1,
                    "provider_field": key,
                    "value": readable_reasoning(item[key]),
                })

        message = {
            "role": item.get("role", "unknown"),
            "content": readable_content(
                item.get("content")
            ),
        }

        if item.get("tool_calls"):
            message["tool_calls"] = [
                readable_call(call)
                for call in item["tool_calls"]
            ]

        for key in ("tool_call_id", "name", "refusal"):
            if item.get(key) is not None:
                message[key] = copy.deepcopy(item[key])

        messages.append(message)

    # Add readable tool names to results when the matching call is present.
    names = {}

    for message in messages:
        for call in message.get("tool_calls", []):
            names[call["id"]] = call["name"]

        if (
            message["role"] == "tool"
            and not message.get("name")
        ):
            name = names.get(
                message.get("tool_call_id")
            )
            if name:
                message["name"] = name

    return messages, reasoning


def display_value(value):
    if isinstance(value, str):
        return value
    return json.dumps(
        value, ensure_ascii=False, indent=2
    )


def fence(value):
    """Fence arbitrary content without breaking embedded SQL fences."""
    text = display_value(value)
    runs = re.findall(r"`+", text)
    marker = "`" * max(
        3,
        max(
            (len(run) + 1 for run in runs),
            default=3,
        ),
    )
    return f"{marker}\n{text}\n{marker}\n"


def render_messages(messages):
    sections = []

    for number, message in enumerate(messages, 1):
        label = message.get(
            "role", "unknown"
        ).capitalize()

        if message.get("name"):
            label += f" — {message['name']}"

        sections.append(
            f"### {number}. {label}\n"
        )

        if message.get("content") not in (None, ""):
            sections.append(
                fence(message["content"])
            )

        if message.get("refusal"):
            sections.append(
                fence(message["refusal"])
            )

        for call in message.get("tool_calls", []):
            sections.append(
                f"Tool: {call.get('name')}\n"
            )
            sections.append(
                fence(call.get("arguments"))
            )

    return "\n".join(sections)


def render_step(step):
    context = step["context"]
    decision = step["decision"]

    parts = [
        f"# Coordinator step {step['step']}\n",
        "## Instructions\n",
        render_messages(context["instructions"]),
        "## Available tools\n",
        ", ".join(context["available_tools"]),
        "\n## Conversation available before this decision\n",
        render_messages(context["messages"]),
    ]

    if context["reasoning"]:
        parts.extend([
            "\n## Prior provider reasoning supplied in this request\n",
            fence(context["reasoning"]),
        ])

    parts.extend([
        "\n## Coordinator decision\n",
        render_messages(decision["messages"]),
    ])

    if decision["reasoning"]:
        parts.extend([
            "\n## Provider reasoning returned with this decision\n",
            fence(decision["reasoning"]),
        ])

    parts.extend([
        "\n## Metadata\n",
        fence(step["metadata"]),
    ])

    return "\n".join(parts)


class DecisionRecorder:
    """Write self-contained step JSON and Markdown without asset hashes."""

    def __init__(self, directory, config):
        self.directory = Path(directory)
        self.config = config
        self.steps = []
        self.errors = []
        self.toolsets = []
        self.lock = Lock()

        self.directory.mkdir(
            parents=True, exist_ok=True
        )
        self.write_index()

    def write_index(self):
        write_json(
            self.directory / "index.json",
            {
                "schema_version": 4,
                "instance_id": self.config["instance_id"],
                "attempt_id": self.config["attempt_id"],
                "steps": self.steps,
                "capture_errors": self.errors,
            },
        )

    # Reuse the same file when the full tool definitions match; save a new file when they change.
    def tool_file(self, definitions):
        for saved, filename in self.toolsets:
            if saved == definitions:
                return filename

        number = len(self.toolsets) + 1
        filename = (
            "tool_definitions.json"
            if number == 1
            else f"tool_definitions_{number:03d}.json"
        )

        write_json(
            self.directory / filename,
            definitions,
        )
        self.toolsets.append((
            copy.deepcopy(definitions),
            filename,
        ))
        return filename

    def capture(self, filename, log_data):
        try:
            data = json.loads(
                redact_config_secrets(
                    log_data, self.config
                )
            )

            # Keep concurrent callbacks from assigning the same step number or overwriting the index.
            with self.lock:
                self._capture(data)

        except Exception as error:
            message = redact_config_secrets(
                str(error), self.config
            )

            with self.lock:
                self.errors.append(message)
                self.write_index()

            print(
                f"Decision capture failed: {message}",
                file=sys.stderr,
                flush=True,
            )

    def _capture(self, data):
        responses_api = (
            data.get("llm_path") == "responses"
        )

        messages, input_reasoning = normalize_messages(
            data.get(
                "input" if responses_api else "messages"
            ) or [],
            responses_api,
        )

        instructions = []

        if responses_api and data.get("instructions"):
            instructions = [{
                "role": "system",
                "content": data["instructions"],
            }]

        # Separate the opening instructions from the conversation so the trace can display them in different sections.
        leading = 0

        while (
            messages
            and messages[0].get("role")
            in {"system", "developer"}
        ):
            instructions.append(
                messages.pop(0)
            )
            leading += 1

        # Adjust the saved message positions after moving the opening instructions out of the history.
        for entry in input_reasoning:
            entry["before_message"] = max(
                1,
                entry["before_message"] - leading,
            )

        # A missing capture field is an error; an explicitly empty tool list is valid.
        if "provider_tools" not in data:
            raise ValueError(
                "Provider tool schemas missing from SDK capture."
            )

        definitions = data["provider_tools"] or []
        tool_file = self.tool_file(definitions)

        tool_names = [
            tool.get("name")
            or (tool.get("function") or {}).get("name")
            or tool.get("type")
            for tool in definitions
        ]

        response = data.get("response") or {}
        finish_reason = None

        if response.get("output") is not None:
            answer, output_reasoning = normalize_messages(
                response["output"], True
            )

        else:
            choices = response.get("choices") or []

            if len(choices) > 1:
                raise ValueError(
                    "Expected one completion per coordinator call."
                )

            choice = choices[0] if choices else {}

            answer, output_reasoning = normalize_messages(
                [choice["message"]]
                if choice.get("message")
                else []
            )
            finish_reason = choice.get("finish_reason")

        number = len(self.steps) + 1
        relative = f"steps/{number:04d}"
        kwargs = data.get("kwargs") or {}
        error = data.get("error")

        # Save what the coordinator could see separately from what it returned on this call.
        step = {
            "schema_version": 4,
            "step": number,
            "context": {
                "instructions": instructions,
                "available_tools": tool_names,
                "tool_definitions_file": tool_file,
                "messages": messages,
                "reasoning": input_reasoning,
            },
            "decision": {
                "messages": answer,
                "reasoning": output_reasoning,
                "finish_reason": finish_reason,
                "provider_status": response.get("status"),
            },
            "metadata": {
                "decision_id": (
                    f"{self.config['attempt_id']}"
                    f":decision-{number:04d}"
                ),
                "instance_id": self.config["instance_id"],
                "attempt_id": self.config["attempt_id"],
                "coordinator_model": self.config["coordinator_model"],
                "worker_model": self.config["worker_model"],
                "condenser_enabled": self.config["condenser_enabled"],
                "capture_stage": "sdk_prepared_provider_call",
                "api_style": (
                    "responses"
                    if responses_api
                    else "chat_completions"
                ),
                "response_id": response.get("id"),
                "timestamp": data.get("timestamp"),
                "latency_sec": data.get("latency_sec"),
                "usage": (
                    data.get("usage_summary")
                    or response.get("usage")
                ),
                "sdk_reported_cost": data.get("cost"),
                "request_parameters": {
                    key: copy.deepcopy(kwargs[key])
                    for key in (
                        "max_tokens",
                        "max_completion_tokens",
                        "max_output_tokens",
                        "temperature",
                        "top_p",
                        "tool_choice",
                        "reasoning",
                    )
                    if key in kwargs
                },
                "sdk_parsed_tool_calls": (
                    data.get("raw_response") is not None
                ),
                "error": (
                    {
                        "type": error.get("type"),
                        "message": error.get("message"),
                    }
                    if isinstance(error, dict)
                    else error
                ),
            },
        }

        write_json(
            self.directory / f"{relative}.json",
            step,
        )

        (
            self.directory / f"{relative}.md"
        ).write_text(
            render_step(step),
            encoding="utf-8",
        )

        # Add this step to the index only after both its JSON and Markdown files have been written.
        self.steps.append({
            "step": number,
            "file": f"{relative}.json",
            "readable_file": f"{relative}.md",
            "has_error": bool(error),
        })

        self.write_index()

        # Optionally keep the captured SDK record after redaction for debugging.
        if self.config.get("raw_traces"):
            write_json(
                self.directory
                / "debug"
                / f"call-{number:04d}.json",
                data,
            )

        print(
            f"Coordinator step {number}: {relative}.md",
            flush=True,
        )


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def native_messages(messages):
    """Convert readable tool calls into native chat tool_calls."""
    result = copy.deepcopy(messages)

    for message in result:
        calls = message.get("tool_calls") or []

        if not calls:
            continue

        message["tool_calls"] = []

        for call in calls:
            if "function" in call:
                message["tool_calls"].append(call)
                continue

            arguments = call.get("arguments", {})

            message["tool_calls"].append({
                "id": call.get("id"),
                "type": "function",
                "function": {
                    "name": call.get("name"),
                    "arguments": (
                        arguments
                        if isinstance(arguments, str)
                        else json.dumps(
                            arguments,
                            ensure_ascii=False,
                        )
                    ),
                },
            })

    return result


def native_tools(definitions):
    tools = []

    for definition in definitions:
        if (
            definition.get("type") == "function"
            and "function" not in definition
        ):
            tools.append({
                "type": "function",
                "function": {
                    key: copy.deepcopy(value)
                    for key, value in definition.items()
                    if key != "type"
                },
            })
        else:
            tools.append(
                copy.deepcopy(definition)
            )

    return tools


def discover_steps(run):
    path = Path(run).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(path)

    if path.is_file():
        if path.parent.name == "steps":
            return [path]
        path = path.parent

    if path.name == "steps":
        files = list(path.glob("*.json"))
    else:
        files = list(path.glob("steps/*.json"))

        if not files:
            files = list(
                path.rglob("steps/*.json")
            )

    if not files:
        raise ValueError(
            f"No coordinator steps found under {path}"
        )

    return sorted(
        files,
        key=lambda item: (
            str(item.parent),
            item.stem,
        ),
    )


def load_context(step, directory):
    """Support self-contained traces and older schema-3 references."""
    context = step["context"]

    if "instructions" in context:
        instructions = context["instructions"]

        relative = Path(
            context["tool_definitions_file"]
        )
        tools_path = (
            directory / relative
        ).resolve()

        # Keep tool-definition references from pointing to files outside this trace directory.
        if not tools_path.is_relative_to(
            directory.resolve()
        ):
            raise ValueError(
                "Tool definitions must be inside the trace directory."
            )

        tools = read_json(tools_path)

    else:
        # Older traces store instructions and tools together in a shared file.
        assets = read_json(
            directory / "assets.json"
        )

        instructions = assets["instructions"][
            context["instructions_ref"]
        ]
        tools = assets["toolsets"][
            context["toolset_ref"]
        ]

    return instructions, context["messages"], tools


def export_run_csv(
    run,
    output,
    *,
    only_tools=None,
    overwrite=False,
):
    """Export one row per call, before DPO candidate generation."""
    step_paths = discover_steps(run)
    output = Path(output).expanduser().resolve()

    if output.exists() and not overwrite:
        raise FileExistsError(
            f"Output exists: {output}; "
            "use --overwrite to replace it."
        )

    rows = []

    for path in step_paths:
        step = read_json(path)
        directory = path.parent.parent
        manifest_path = directory / "trace.json"

        manifest = (
            read_json(manifest_path)
            if manifest_path.exists()
            else {}
        )

        instructions, history, tools = load_context(
            step, directory
        )
        answer = (
            step["decision"].get("messages") or []
        )

        names = [
            call.get("name")
            or (call.get("function") or {}).get("name")
            for message in answer
            for call in message.get("tool_calls", [])
        ]

        if (
            only_tools
            and not set(names).intersection(only_tools)
        ):
            continue

        metadata = copy.deepcopy(
            step.get("metadata") or {}
        )

        for key in (
            "instance_id",
            "attempt_id",
            "coordinator_model",
            "worker_model",
            "base_commit",
            "repo",
        ):
            if (
                key not in metadata
                and key in manifest
            ):
                metadata[key] = manifest[key]

        source_id = (
            metadata.get("decision_id")
            or step.get("decision_id")
        )

        # Put instructions back before the conversation, and keep the observed reply separate.
        messages = native_messages(
            instructions + history
        )
        completion = native_messages(answer)

        # Flag rows that may need review instead of silently dropping them.
        warnings = []

        if any(
            message.get("role") not in {
                "system",
                "developer",
                "user",
                "assistant",
                "tool",
            }
            for message in messages + completion
        ):
            warnings.append(
                "Contains provider-specific items; "
                "review before training."
            )

        if not completion:
            warnings.append(
                "No assistant continuation was returned."
            )

        if metadata.get("sdk_parsed_tool_calls"):
            warnings.append(
                "SDK parsed the provider output "
                "into structured tool calls."
            )

        if step.get("schema_version") == 3:
            warnings.append(
                "Legacy trace omitted provider reasoning; "
                "it cannot be recovered here."
            )

        # Write readable columns for inspection and JSON columns for downstream scripts.
        rows.append({
            "example_id": (
                source_id
                or f"{directory.name}:step-{step['step']}"
            ),
            "instance_id": metadata.get(
                "instance_id", ""
            ),
            "attempt_id": metadata.get(
                "attempt_id", ""
            ),
            "step": step["step"],
            "coordinator_model": metadata.get(
                "coordinator_model", ""
            ),
            "worker_model": metadata.get(
                "worker_model", ""
            ),
            "system_instructions": render_messages(
                instructions
            ),
            "context": render_messages(history),
            "original_response": render_messages(answer),
            "decision_tools": ", ".join(
                name for name in names if name
            ),
            "messages_json": json.dumps(
                messages, ensure_ascii=False
            ),
            "tools_json": json.dumps(
                native_tools(tools),
                ensure_ascii=False,
            ),
            "original_completion_json": json.dumps(
                completion, ensure_ascii=False
            ),
            "context_reasoning_json": json.dumps(
                step["context"].get("reasoning", []),
                ensure_ascii=False,
            ),
            "response_reasoning_json": json.dumps(
                step["decision"].get("reasoning", []),
                ensure_ascii=False,
            ),
            "has_error": bool(metadata.get("error")),
            "metadata_json": json.dumps(
                metadata, ensure_ascii=False
            ),
            "conversion_warnings_json": json.dumps(
                warnings, ensure_ascii=False
            ),
            "source_trace": str(path),
        })

    if not rows:
        raise ValueError(
            "No steps matched the requested tool filter."
        )

    output.parent.mkdir(
        parents=True, exist_ok=True
    )
    temporary = output.with_name(
        f".{output.name}.{uuid.uuid4().hex}.tmp"
    )

    try:
        with temporary.open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0]),
                quoting=csv.QUOTE_ALL,
            )
            writer.writeheader()
            writer.writerows(rows)

        if output.exists() and not overwrite:
            raise FileExistsError(output)

        temporary.replace(output)

    finally:
        temporary.unlink(missing_ok=True)

    return len(rows)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Export readable coordinator steps to a CSV "
            "for candidate generation."
        )
    )
    parser.add_argument(
        "run",
        type=Path,
        help=(
            "Trace folder, outer task run folder, "
            "trace.json, or individual step."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--only-tools",
        nargs="+",
        help="Optional filter, e.g. task finish.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    try:
        count = export_run_csv(
            args.run,
            args.output,
            only_tools=args.only_tools,
            overwrite=args.overwrite,
        )
    except (OSError, ValueError, KeyError) as error:
        parser.exit(
            1,
            f"Export failed: {error}\n",
        )

    print(
        f"Exported {count} coordinator decisions "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()