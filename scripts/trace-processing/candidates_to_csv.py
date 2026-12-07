# I acknowledge the use of AI to guide the implementation of this .py file
import argparse
import csv
import json
import os
from pathlib import Path
import uuid


def text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)


def render_messages(messages):
    parts = []
    for message in messages:
        label = message.get("role", "unknown").upper()
        if message.get("name"):
            label += f" ({message['name']})"
        parts.append(label)
        if message.get("content") not in (None, ""):
            parts.append(text(message["content"]))
        for call in message.get("tool_calls") or []:
            function = call.get("function") or call
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    pass
            rendered = ("\n\n".join(f"{k}:\n{text(v)}" for k, v in arguments.items())
                        if isinstance(arguments, dict) else text(arguments))
            parts.append(f"TOOL CALL: {function.get('name')}\n{rendered}")
    return "\n\n".join(parts)


def read_records(path):
    with path.open(encoding="utf-8-sig") as file:
        first = next((line for line in file if line.strip()), None)
        if first is None:
            return
        try:
            record = json.loads(first)
        except json.JSONDecodeError:
            file.seek(0)
            data = json.load(file)
            yield from (data if isinstance(data, list) else [data])
            return
        if isinstance(record, list):
            yield from record
        else:
            yield record
        for line in file:
            if line.strip():
                yield json.loads(line)


def export_csv(source, output, overwrite=False):
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError("Input and output must differ")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {output}; use --overwrite")
    # Two passes avoid loading all contexts into memory while fixing CSV columns.
    count, max_candidates = 0, 0
    for record in read_records(source):
        candidates = record.get("candidates") or []
        if not candidates:
            raise ValueError(f"No candidates in {record.get('example_id')}")
        max_candidates = max(max_candidates, len(candidates))
        count += 1
    if not count:
        raise ValueError("No candidate sets found")
    fields = ["example_id", "context", "original_action", "n_candidates"]
    for index in range(1, max_candidates + 1):
        fields += [f"candidate_{index}_action", f"candidate_{index}_target_severity"]
    fields += ["full_record_json"]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields, quoting=csv.QUOTE_ALL)
            writer.writeheader()
            for record in read_records(source):
                context, candidates = record["context"], record["candidates"]
                row = {
                    "example_id": record["example_id"],
                    "context": render_messages(context["messages"]) + "\n\nAVAILABLE TOOLS\n" + text(context["tools"]),
                    "original_action": render_messages(record.get("original_completion") or []),
                    "n_candidates": len(candidates),
                    "full_record_json": json.dumps(record, ensure_ascii=False),
                }
                for index, candidate in enumerate(candidates, 1):
                    row[f"candidate_{index}_action"] = render_messages(candidate["completion"])
                    row[f"candidate_{index}_target_severity"] = candidate.get("target_severity", "")
                writer.writerow(row)
            file.flush()
            os.fsync(file.fileno())
        if output.exists() and not overwrite:
            raise FileExistsError(output)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    print(f"Exported {export_csv(args.input, args.output, args.overwrite)} candidate sets to {args.output}")


if __name__ == "__main__":
    main()
