# I acknowledge the use of AI to guide the implementation of this .py file

import argparse
import csv
import json
from pathlib import Path
import random
import sys


CELL_LIMIT = 30000


def render_value(value):
    """Decode JSON containers and render their contents for humans."""
    if value is None:
        return ""

    if isinstance(value, str):
        stripped = value.strip()

        # Tool results can contain JSON serialized inside a string.
        if stripped.startswith(("{", "[", '"')):
            try:
                decoded = json.loads(stripped)
            except json.JSONDecodeError:
                pass
            else:
                if decoded != value:
                    return render_value(decoded)

        return value.replace("\r\n", "\n").replace("\r", "\n")

    if isinstance(value, list):
        if all(isinstance(item, str) for item in value):
            return "\n".join(render_value(item) for item in value)

        return "\n\n".join(
            render_value(item)
            for item in value
        )

    if isinstance(value, dict):
        # Repository search results.
        if {"path", "line", "text"} <= value.keys():
            return (
                f"{value['path']}:{value['line']}\n"
                f"{render_value(value['text'])}"
            )

        # Text content blocks.
        if value.get("type") in {"text", "input_text", "output_text"}:
            return render_value(value.get("text", ""))

        return "\n\n".join(
            f"{key}:\n{render_value(item)}"
            for key, item in value.items()
        )

    return str(value)


def render_messages(messages, exclude_system=False):
    sections = []

    for message in messages:
        role = message.get("role", "unknown")

        if exclude_system and role in {"system", "developer"}:
            continue

        label = role.upper()
        if message.get("name"):
            label += f" ({message['name']})"

        parts = [label]
        content = render_value(message.get("content"))

        if content:
            parts.append(content)

        for call in message.get("tool_calls") or []:
            function = call.get("function") or call
            arguments = function.get("arguments", {})

            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    pass

            parts.append(
                f"TOOL CALL: {function.get('name', 'unknown')}"
            )
            parts.append(render_value(arguments))

        sections.append("\n\n".join(parts))

    return "\n\n--------------------\n\n".join(sections)


def split_cells(text):
    """Keep each cell below Excel's limit without discarding text."""
    chunks = []

    while len(text) > CELL_LIMIT:
        boundary = text.rfind("\n", 0, CELL_LIMIT)

        if boundary <= 0:
            boundary = CELL_LIMIT
        else:
            boundary += 1

        chunks.append(text[:boundary])
        text = text[boundary:]

    chunks.append(text)
    return chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.count < 1:
        parser.error("--count must be positive")

    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

    contexts = {}

    with args.csv.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {
            "example_id",
            "prompt_json",
            "chosen_json",
            "rejected_json",
            "training_eligible",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            parser.error(f"Missing columns: {sorted(missing)}")

        for row in reader:
            eligible = row["training_eligible"].strip().lower()

            if eligible not in {"true", "1", "yes"}:
                continue

            if row.get("format_error"):
                continue

            contexts.setdefault(row["example_id"], []).append(row)

    if len(contexts) < args.count:
        parser.error(
            f"Only {len(contexts)} eligible contexts available; "
            f"requested {args.count}"
        )

    rng = random.Random(args.seed)
    selected_ids = rng.sample(sorted(contexts), args.count)
    reviews = []

    for number, example_id in enumerate(selected_ids, 1):
        row = rng.choice(contexts[example_id])

        reviews.append({
            "review_id": number,
            "instance_id": row.get("instance_id", ""),
            "example_id": example_id,
            "context": split_cells(
                render_messages(
                    json.loads(row["prompt_json"]),
                    exclude_system=True,
                )
            ),
            "option_1": split_cells(
                render_messages(json.loads(row["chosen_json"]))
            ),
            "option_2": split_cells(
                render_messages(json.loads(row["rejected_json"]))
            ),
        })

    column_counts = {
        name: max(len(review[name]) for review in reviews)
        for name in ("context", "option_1", "option_2")
    }

    def column_name(name, number):
        if column_counts[name] == 1:
            return name
        return f"{name}_part_{number}"

    fields = ["review_id", "instance_id", "example_id"]

    for name, count in column_counts.items():
        fields.extend(
            column_name(name, number)
            for number in range(1, count + 1)
        )

    fields.extend(["developer_choice", "notes"])

    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Avoid overwriting an existing file with reviewer annotations.
    with args.output.open(
        "x",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()

        for review in reviews:
            output = {
                key: review[key]
                for key in ("review_id", "instance_id", "example_id")
            }

            for name in column_counts:
                for number, chunk in enumerate(review[name], 1):
                    output[column_name(name, number)] = chunk

            output["developer_choice"] = ""
            output["notes"] = ""
            writer.writerow(output)

    print(f"Saved {len(reviews)} examples to {args.output}")
    print("Read numbered context columns in order.")
    print("Choices: 1, 2, tie, neither, insufficient_context")


if __name__ == "__main__":
    main()