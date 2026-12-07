#!/usr/bin/env python3
"""Count resolved tasks, empty patches, and non-empty patches."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_path", type=Path)
    args = parser.parse_args()

    run_path = args.run_path

    if not run_path.exists():
        parser.error(f"Path not found: {run_path}")

    files = [run_path] if run_path.is_file() else run_path.rglob("*.json")

    results = {}
    patches = {}
    reports = set()

    def record(instance_id, resolved, path, detailed):
        # Prefer detailed reports, then the newest report.
        priority = (detailed, path.stat().st_mtime_ns)
        previous = results.get(instance_id)

        if previous is None or priority > previous["priority"]:
            results[instance_id] = {
                "resolved": resolved,
                "priority": priority,
            }

        reports.add(str(path))

    def record_patch(instance_id, has_changes, path):
        priority = path.stat().st_mtime_ns
        previous = patches.get(instance_id)

        if previous is None or priority > previous["priority"]:
            patches[instance_id] = {
                "has_changes": has_changes,
                "priority": priority,
            }

    for path in files:
        if any(
            part in {"traces", ".git", "node_modules"}
            for part in path.parts
        ):
            continue

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue

        if not isinstance(data, dict):
            continue

        # Per-task evaluation reports.
        for instance_id, details in data.items():
            if (
                "__" in instance_id
                and isinstance(details, dict)
                and isinstance(details.get("resolved"), bool)
            ):
                record(instance_id, details["resolved"], path, detailed=True)

        # Single-result reports.
        if (
            isinstance(data.get("instance_id"), str)
            and isinstance(data.get("resolved"), bool)
        ):
            record(
                data["instance_id"],
                data["resolved"],
                path,
                detailed=True,
            )

        # Aggregate evaluation reports.
        for field, resolved in (
            ("resolved_ids", True),
            ("unresolved_ids", False),
            ("empty_patch_ids", False),
        ):
            ids = data.get(field)

            if isinstance(ids, list):
                for instance_id in ids:
                    if isinstance(instance_id, str):
                        record(instance_id, resolved, path, detailed=False)

        empty_ids = data.get("empty_patch_ids")
        submitted_ids = data.get("submitted_ids")

        if isinstance(empty_ids, list):
            empty_ids = {
                instance_id
                for instance_id in empty_ids
                if isinstance(instance_id, str)
            }

            for instance_id in empty_ids:
                record_patch(instance_id, False, path)

            # Submitted tasks outside empty_patch_ids have non-empty patches.
            if isinstance(submitted_ids, list):
                for instance_id in submitted_ids:
                    if isinstance(instance_id, str):
                        record_patch(
                            instance_id,
                            instance_id not in empty_ids,
                            path,
                        )

    # Read exported patches when aggregate patch information is unavailable.
    for instance_id in results:
        if instance_id in patches:
            continue

        if run_path.is_dir():
            candidates = []
            for path in run_path.rglob("provenance.json"):
                try:
                    provenance = json.loads(path.read_text(encoding="utf-8"))
                    if provenance.get("instance_id") == instance_id:
                        patch = path.parent / "patch.diff"
                        if patch.is_file():
                            candidates.append(patch)
                except (OSError, UnicodeError, json.JSONDecodeError):
                    continue

            if candidates:
                patch = max(candidates, key=lambda path: path.stat().st_mtime_ns)
                record_patch(
                    instance_id,
                    bool(patch.read_bytes().strip()),
                    patch,
                )

    if not results:
        print(f"No evaluation results found under: {run_path}")
        print("Tasks without evaluation reports are not counted.")
        return

    resolved = sorted(
        instance_id
        for instance_id, result in results.items()
        if result["resolved"]
    )
    unresolved = sorted(set(results) - set(resolved))

    empty = [
        instance_id
        for instance_id in results
        if instance_id in patches
        and not patches[instance_id]["has_changes"]
    ]
    changed = [
        instance_id
        for instance_id in results
        if instance_id in patches
        and patches[instance_id]["has_changes"]
    ]
    unknown = len(results) - len(empty) - len(changed)

    print(f"Evaluation report files: {len(reports)}")
    print(f"Tasks with resolution results: {len(results)}")
    print(f"Successfully resolved: {len(resolved)}")
    print(f"Unresolved (including empty patches): {len(unresolved)}")
    print(f"Empty patches: {len(empty)}")
    print(f"Non-empty patches (file changes): {len(changed)}")
    print(f"Unknown patch status: {unknown}")
    print(f"Resolution rate: {len(resolved) / len(results):.1%}")

    print("\nResolved tasks:")
    for instance_id in resolved:
        print(f"  {instance_id}")

    print("\nUnresolved tasks:")
    for instance_id in unresolved:
        print(f"  {instance_id}")


if __name__ == "__main__":
    main()