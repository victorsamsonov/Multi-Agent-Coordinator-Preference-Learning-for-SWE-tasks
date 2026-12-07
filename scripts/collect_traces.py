#!/usr/bin/env python3
"""Collect coordinator traces for tasks in a metadata CSV."""

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import uuid


TERRA = "openai/gpt-6.1-terra-pro"

LEDGER_FIELDS = [
    "attempt_id",
    "instance_id",
    "repo",
    "base_commit",
    "started_at",
    "finished_at",
    "status",
    "returncode",
    "decision_count",
    "run_directory",
    "log_path",
    "coordinator_model",
    "worker_model",
    "condenser_enabled",
    "error",
]


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def git(*arguments):
    return subprocess.check_output(
        ["git", *map(str, arguments)],
        text=True,
        stderr=subprocess.PIPE,
    ).strip()


def run_logged(command, cwd, log_path, env=None):
    """Print command output and save it to a log."""
    command = list(map(str, command))
    log_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n$ {shlex.join(command)}", flush=True)

    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{timestamp()}] {shlex.join(command)}\n")

        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            # Give the command its own process group so Ctrl+C can stop it.
            start_new_session=True,
        )

        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()

            return process.wait()

        except KeyboardInterrupt:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)

                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)

                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()

            raise


def append_record(path, record):
    """Add an attempt to the ledger."""
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not path.exists() or path.stat().st_size == 0

    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=LEDGER_FIELDS)

        if needs_header:
            writer.writeheader()

        writer.writerow(record)
        file.flush()
        os.fsync(file.fileno())


def read_ledger(path):
    if not path.exists() or not path.stat().st_size:
        return []

    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != LEDGER_FIELDS:
            raise ValueError(f"Unexpected ledger columns: {path}")

        return list(reader)


def ensure_worktree(task, repos_root, worktree_root, log_path, cwd):
    """Create or reuse a clean checkout at the task's base commit."""
    instance = task["instance_id"]
    repository = task["repo"]
    commit = task["base_commit"]
    worktree = worktree_root / instance

    if worktree.exists():
        checkout_root = Path(
            git("-C", worktree, "rev-parse", "--show-toplevel")
        ).resolve()

        if checkout_root != worktree.resolve():
            raise RuntimeError(f"Not a standalone checkout: {worktree}")

        if git("-C", worktree, "rev-parse", "HEAD").lower() != commit.lower():
            raise RuntimeError(
                f"{worktree}: HEAD differs from base_commit; "
                "refusing to reset existing work."
            )

        if git("-C", worktree, "status", "--porcelain"):
            raise RuntimeError(
                f"{worktree}: checkout has local changes; "
                "refusing to use a modified task baseline."
            )

        return worktree

    name = repository.split("/")[-1]
    source = repos_root / name / name
    source.parent.mkdir(parents=True, exist_ok=True)

    if not source.exists():
        code = run_logged(
            ["git", "clone", f"https://github.com/{repository}.git", source],
            cwd,
            log_path,
        )
        if code:
            raise RuntimeError(f"Cloning {repository} failed")

    origin = git("-C", source, "remote", "get-url", "origin")
    origin = (
        origin.replace("git@github.com:", "https://github.com/")
        .rstrip("/")
        .removesuffix(".git")
    )

    if origin != f"https://github.com/{repository}":
        raise RuntimeError(f"Repository origin mismatch: {source}")

    # Fetch the base commit only if the local repository lacks it.
    available = subprocess.run(
        ["git", "-C", str(source), "cat-file", "-e", f"{commit}^{{commit}}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0

    if not available:
        code = run_logged(
            ["git", "-C", source, "fetch", "origin", commit],
            cwd,
            log_path,
        )
        if code:
            raise RuntimeError(f"Fetching {commit} failed")

    worktree.parent.mkdir(parents=True, exist_ok=True)

    code = run_logged(
        ["git", "-C", source, "worktree", "add", "--detach", worktree, commit],
        cwd,
        log_path,
    )
    if code:
        raise RuntimeError(f"Creating worktree failed: {worktree}")

    return worktree


def count_decisions(run_directory):
    """Count coordinator decision files."""
    if not run_directory:
        return 0

    traces = Path(run_directory) / "traces"
    count = 0

    for path in traces.rglob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue

        if (
            isinstance(record, dict)
            and isinstance(record.get("context"), dict)
            and isinstance(record.get("decision"), dict)
            and "step" in record
        ):
            count += 1

    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--run-name-prefix", default="")
    parser.add_argument("--metadata-path", type=Path)
    parser.add_argument("--repos-root", type=Path)
    parser.add_argument("--worktree-root", type=Path)
    parser.add_argument("--task-container-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum pending tasks attempted; 0 = all.",
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--instance-id", action="append")
    parser.add_argument("--coordinator-steps", type=int, default=30)
    parser.add_argument("--worker-steps", type=int, default=45)
    parser.add_argument("--max-response-tokens", type=int, default=8192)
    parser.add_argument("--coordinator-model", default=TERRA)
    parser.add_argument("--coordinator-base-url", default=None)
    parser.add_argument(
        "--condenser",
        choices=["true", "false"],
        default="false",
    )
    parser.add_argument("--port", type=int, default=18001)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.limit < 0 or args.offset < 0:
        parser.error("--limit and --offset must be nonnegative")

    if min(
        args.coordinator_steps,
        args.worker_steps,
        args.max_response_tokens,
    ) < 1:
        parser.error("Step and token limits must be positive")

    root = args.root.expanduser().resolve()
    metadata = (
        args.metadata_path or root / "swebench-lite-repos/dev_metadata.csv"
    ).expanduser().resolve()
    repos_root = (
        args.repos_root or root / "swebench-lite-repos"
    ).expanduser().resolve()
    worktree_root = (
        args.worktree_root or repos_root / "worktrees"
    ).expanduser().resolve()
    task_dir = (
        args.task_container_dir or root / "multi-agent-environment"
    ).expanduser().resolve()
    output_dir = (
        args.output_dir or task_dir / "dpo_data/dpo_trace_data/terra_collection"
    ).expanduser().resolve()

    task_script = Path(__file__).resolve().with_name("task_run.sh")
    ledger = output_dir / "collection_attempts.csv"

    if not task_script.is_file():
        parser.error(f"Task script not found: {task_script}")

    with metadata.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"instance_id", "repo", "base_commit"}

        if not required <= set(reader.fieldnames or []):
            parser.error(f"Metadata requires columns: {sorted(required)}")

        tasks = list(reader)

    seen = set()

    for task in tasks:
        for key in required:
            task[key] = task[key].strip()

        instance = task["instance_id"]

        if instance in seen:
            parser.error(f"Duplicate instance ID: {instance}")
        seen.add(instance)

        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", instance):
            parser.error(f"Invalid instance ID: {instance}")

        if not re.fullmatch(
            r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", task["repo"]
        ):
            parser.error(f"Invalid repository: {task['repo']}")

        if not re.fullmatch(r"[0-9a-fA-F]{40}", task["base_commit"]):
            parser.error(f"Invalid base_commit: {instance}")

    if args.instance_id:
        unknown = set(args.instance_id) - seen
        if unknown:
            parser.error(f"Unknown instance IDs: {sorted(unknown)}")

        tasks = [
            task for task in tasks
            if task["instance_id"] in args.instance_id
        ]

    tasks = tasks[args.offset:]
    output_dir.mkdir(parents=True, exist_ok=True)

    # Only one collector can use this ledger at a time.
    with (output_dir / "collection.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another collector is using this output directory")

        records = read_ledger(ledger)

        # Completed means the command succeeded and decision files still exist.
        # Use separate output directories for different model experiments.
        completed = {
            (record["instance_id"], record["base_commit"].lower())
            for record in records
            if (
                record["status"] == "completed"
                and count_decisions(record["run_directory"]) > 0
            )
        }

        # Failed, partial and interrupted tasks are attempted again.
        pending = [
            task for task in tasks
            if (
                task["instance_id"], task["base_commit"].lower()
            ) not in completed
        ]

        if args.limit:
            pending = pending[:args.limit]

        print(f"Selected metadata tasks: {len(tasks)}")
        print(f"Pending tasks this invocation: {len(pending)}")
        print(f"Coordinator: {args.coordinator_model}")
        print(f"Coordinator endpoint: {args.coordinator_base_url or 'default'}")
        print(f"Workers: {TERRA}")
        print(f"Condenser: {args.condenser}")
        print(f"Ledger: {ledger}")

        if args.dry_run:
            for task in pending:
                print(f"  {task['instance_id']} @ {task['base_commit']}")
            return

        failures = 0

        for index, task in enumerate(pending, 1):
            instance = task["instance_id"]
            attempt = (
                datetime.now().strftime("%Y%m%d-%H%M%S")
                + "-" + uuid.uuid4().hex[:8]
            )
            log_path = output_dir / "logs" / f"{instance}-{attempt}.log"

            record = dict.fromkeys(LEDGER_FIELDS, "")
            record.update(
                attempt_id=attempt,
                instance_id=instance,
                repo=task["repo"],
                base_commit=task["base_commit"],
                started_at=timestamp(),
                status="failed",
                coordinator_model=args.coordinator_model,
                worker_model=TERRA,
                condenser_enabled=args.condenser,
                log_path=str(log_path),
                decision_count=0,
            )

            print(f"\n[{index}/{len(pending)}] {instance}", flush=True)
            interrupted = False
            before = None

            try:
                ensure_worktree(
                    task, repos_root, worktree_root, log_path, root
                )

                runs = (
                    args.runs_dir or task_dir / "runs"
                ).expanduser().resolve()

                run_pattern = (
                    f"{args.run_name_prefix}-" if args.run_name_prefix else ""
                ) + f"{instance}-*"

                # Compare folders before and after to locate this attempt.
                before = set(runs.glob(run_pattern))

                env = os.environ.copy()

                # Use the supplied endpoint, or remove a stale endpoint.
                if args.coordinator_base_url:
                    env["COORDINATOR_BASE_URL"] = args.coordinator_base_url
                else:
                    env.pop("COORDINATOR_BASE_URL", None)

                env.update(
                    PYTHON=sys.executable,
                    METADATA_PATH=str(metadata),
                    WORKTREE_ROOT=str(worktree_root),
                    COORDINATOR_MODEL=args.coordinator_model,
                    WORKER_MODEL=TERRA,
                    COORDINATOR_STEPS=str(args.coordinator_steps),
                    WORKER_STEPS=str(args.worker_steps),
                    COORDINATOR_MAX_RESPONSE_TOKENS=str(
                        args.max_response_tokens
                    ),
                    RUNS_DIR=str(runs),
                    RUN_NAME_PREFIX=args.run_name_prefix,
                    CONDENSER_ENABLED=args.condenser,
                    PORT=str(args.port),
                    SKIP_EVALUATION="true",
                )

                record["returncode"] = run_logged(
                    ["bash", task_script, instance],
                    task_dir,
                    log_path,
                    env,
                )

            except KeyboardInterrupt:
                interrupted = True
                record["status"] = "interrupted"
                record["error"] = "Interrupted by user"

            except Exception as exc:
                record["error"] = str(exc)

            finally:
                if before is not None:
                    created = sorted(
                        set(runs.glob(run_pattern)) - before
                    )

                    if len(created) == 1:
                        record["run_directory"] = str(created[0].resolve())
                        record["decision_count"] = count_decisions(created[0])
                    elif not record["error"]:
                        record["error"] = (
                            f"Expected one new run directory; found {len(created)}"
                        )

                if not interrupted:
                    if (
                        record["returncode"] == 0
                        and record["decision_count"] > 0
                        and not record["error"]
                    ):
                        record["status"] = "completed"
                    else:
                        record["status"] = (
                            "partial" if record["decision_count"] else "failed"
                        )
                        if not record["error"]:
                            record["error"] = (
                                "task_run.sh failed or no decision traces found"
                            )

                record["finished_at"] = timestamp()
                append_record(ledger, record)

            print(
                f"{record['status'].upper()}: {instance}; "
                f"decisions={record['decision_count']}; "
                f"run={record['run_directory'] or '(none)'}",
                flush=True,
            )

            if record["error"]:
                print(record["error"], file=sys.stderr)

            if interrupted:
                raise SystemExit(130)

            if record["status"] != "completed":
                failures += 1
                if args.fail_fast:
                    break

        print(f"\nCollection finished. Ledger: {ledger}")
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()