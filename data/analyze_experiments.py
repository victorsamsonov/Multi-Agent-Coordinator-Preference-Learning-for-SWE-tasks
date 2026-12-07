#!/usr/bin/env python3
"""Plot DPO losses and compare coordinator traces listed in a JSON manifest."""

import argparse
import csv
import json
import re
from textwrap import fill
from collections import Counter
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def experiment_paths(manifest, value):
    return (manifest.parent / value).expanduser() if not value.startswith("~") else Path(value).expanduser()


def plot_loss(ax, directory, name, filename):
    with (directory / filename).open(newline="", encoding="utf-8-sig") as file:
        # If training was resumed, use the last logged value at each step.
        latest = {int(row["step"]): float(row["loss"]) for row in csv.DictReader(file)}
    if not latest:
        raise ValueError(f"No loss rows in {directory / filename}")
    steps = sorted(latest)
    ax.plot(steps, [latest[step] for step in steps], marker=".", label=name)


def tool_status(message):
    text = json.dumps(message.get("content", ""), ensure_ascii=False)
    if re.search(r"error validating tool|failed to execute task|unknown agent", text, re.I):
        return "rejected"
    if re.search(r"Task ID:\s*task[_-][\w-]+", text, re.I) or "WORKER REPORT / EXECUTION STATUS" in text:
        return "accepted"
    return "unknown"


def diagnose(steps):
    accepted, rejected, total, observed = set(), set(), 0, 0
    for index, step in enumerate(steps):
        messages = step["decision"].get("messages") or []
        calls = [call for msg in messages for call in msg.get("tool_calls") or []]
        old = (step.get("context") or {}).get("messages") or []
        following = (steps[index + 1].get("context") or {}).get("messages") or [] if index + 1 < len(steps) else []
        # Only use observations added since this decision, never older tool results.
        fresh = [msg for msg in following[len(old):] if msg.get("role") == "tool"] if following[:len(old)] == old else []
        for call in calls:
            if (call.get("function") or call).get("name") != "task":
                continue
            total += 1
            call_id = call.get("id")
            results = [m for m in fresh if call_id and m.get("tool_call_id") == call_id]
            if not results and len(calls) == len(fresh) == 1:
                if not call_id or not fresh[0].get("tool_call_id"):
                    results = fresh
            statuses = {tool_status(m) for m in results}
            if "rejected" in statuses:
                observed += 1
                rejected.add(index)
            elif "accepted" in statuses:
                observed += 1
                accepted.add(index)

    # A rejection is scorable if it recovered or both follow-up decisions
    # had a subsequent context in which their tool results could be observed.
    recovered = {i for i in rejected if any(i < j <= i + 2 for j in accepted)}
    scorable = recovered | {i for i in rejected if i + 3 < len(steps)}
    return {
        "first_valid_delegation_step": steps[min(accepted)]["step"] if accepted else None,
        "delegation_calls_observed": observed,
        "delegation_calls_unclassified": total - observed,
        "rejected_delegation_steps": len(rejected),
        "recovery_eligible_steps": len(scorable),
        "recovered_within_two_steps": len(recovered),
    }


def trace_metrics(root, experiment):
    if not root.is_dir():
        raise ValueError(f"Trace directory not found: {root}")
    attempts = {}
    step_groups = {}
    seen = set()
    for path in sorted(root.rglob("steps/*.json")):
        step = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(step.get("decision"), dict) or "step" not in step:
            continue
        meta = step.get("metadata") or {}
        attempt = meta.get("attempt_id") or str(path.parent.parent.relative_to(root))
        identity = (attempt, step["step"])
        if identity in seen:
            continue
        seen.add(identity)
        step_groups.setdefault(attempt, []).append(step)
        row = attempts.setdefault(attempt, {
            "experiment": experiment, "attempt_id": attempt,
            "instance_id": meta.get("instance_id", ""),
            "steps": 0, "tool_calls": 0, "delegations": 0,
            "finish_calls": 0, "request_errors": 0,
            "steps_with_token_usage": 0, "reported_tokens": 0,
            "steps_with_latency": 0, "reported_latency_seconds": 0.0,
        })
        row["steps"] += 1
        row["request_errors"] += bool(meta.get("error"))
        for message in step["decision"].get("messages") or []:
            for call in message.get("tool_calls") or []:
                name = (call.get("function") or call).get("name")
                row["tool_calls"] += 1
                row["delegations"] += name == "task"
                row["finish_calls"] += name == "finish"
        usage = meta.get("usage") or {}
        total = usage.get("total_tokens")
        if total is None:
            inp = usage.get("prompt_tokens", usage.get("input_tokens"))
            out = usage.get("completion_tokens", usage.get("output_tokens"))
            if inp is not None and out is not None:
                total = inp + out
        if total is not None:
            row["steps_with_token_usage"] += 1
            row["reported_tokens"] += total
        if meta.get("latency_sec") is not None:
            row["steps_with_latency"] += 1
            row["reported_latency_seconds"] += meta["latency_sec"]
    if not attempts:
        raise ValueError(f"No coordinator step JSON found under {root}")
    for attempt, row in attempts.items():
        row.update(diagnose(sorted(step_groups[attempt], key=lambda step: step["step"])))
    return list(attempts.values())


def summarize(rows):
    metrics = {}
    for output, field in (
        ("mean_steps", "steps"), ("mean_tool_calls", "tool_calls"),
        ("mean_delegations", "delegations"), ("mean_request_errors", "request_errors"),
    ):
        metrics[output] = mean(row[field] for row in rows)
    metrics["finish_call_rate"] = mean(row["finish_calls"] > 0 for row in rows)
    metrics["attempts"] = len(rows)
    metrics["unique_tasks"] = len({row["instance_id"] for row in rows if row["instance_id"]})
    metrics["duplicate_task_attempts"] = sum(
        n - 1 for n in Counter(row["instance_id"] for row in rows if row["instance_id"]).values()
    )
    for label, count, value in (
        ("tokens", "steps_with_token_usage", "reported_tokens"),
        ("latency_seconds", "steps_with_latency", "reported_latency_seconds"),
    ):
        complete = [row[value] for row in rows if row[count] == row["steps"]]
        metrics[f"mean_reported_{label}_complete_attempts"] = mean(complete) if complete else None
        metrics[f"attempts_with_complete_{label}"] = len(complete)
    first = [r["first_valid_delegation_step"] for r in rows if r["first_valid_delegation_step"] is not None]
    eligible = sum(r["recovery_eligible_steps"] for r in rows)
    recovered = sum(r["recovered_within_two_steps"] for r in rows)
    metrics.update(
        attempts_with_valid_delegation=len(first),
        observed_valid_delegation_rate=len(first) / len(rows),
        median_first_valid_delegation_step=median(first) if first else None,
        recovery_eligible_steps=eligible,
        recovered_within_two_steps=recovered,
        delegation_recovery_rate=recovered / eligible if eligible else None,
    )
    return metrics


def benchmark_outcomes(root, separate=False):
    # Standard reports live in each attempt's evaluation folder.
    pattern = "*.json" if separate else "evaluation/*.json"
    paths = sorted(root.rglob(pattern), key=lambda p: (p.stat().st_mtime_ns, str(p)))
    outcomes = {}
    fields = (
        ("completed_ids", "completed"),
        ("error_ids", "failed"),
        ("infra_failure_ids", "failed"),
        ("ambiguous_failure_ids", "failed"),
        ("unresolved_ids", "unresolved"),
        ("empty_patch_ids", "empty_patch"),
        ("resolved_ids", "resolved"),
    )
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            continue
        for field, status in fields:
            ids = report.get(field)
            if isinstance(ids, list):
                outcomes.update({task: status for task in ids if isinstance(task, str)})
        for task, result in report.items():
            if "__" in task and isinstance(result, dict) and isinstance(result.get("resolved"), bool):
                outcomes[task] = "resolved" if result["resolved"] else "unresolved"
    return outcomes


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON list of experiment settings")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    experiments = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(experiments, list) or not experiments:
        parser.error("The manifest must contain a nonempty list of experiments.")
    names = [experiment["name"] for experiment in experiments]
    if len(set(names)) != len(names):
        parser.error("Experiment names must be unique.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries, attempts = [], []
    for index, experiment in enumerate(experiments, 1):
        name = experiment["name"]
        include_training = experiment["include_training"]
        if not isinstance(include_training, bool):
            parser.error(f"{name}: include_training must be true or false.")
        trace_root = experiment_paths(args.manifest, experiment["trace_dir"])
        rows = trace_metrics(trace_root, name)
        attempts.extend(rows)
        evaluation_dir = experiment.get("evaluation_dir")
        report_root = experiment_paths(args.manifest, evaluation_dir) if evaluation_dir else trace_root
        if not report_root.is_dir():
            parser.error(f"Evaluation directory not found: {report_root}")
        outcomes = benchmark_outcomes(report_root, separate=bool(evaluation_dir))
        scored = sum(status in {"resolved", "unresolved", "empty_patch"} for status in outcomes.values())
        solved = sum(status == "resolved" for status in outcomes.values())
        summaries.append({
            "experiment": name,
            "include_training": include_training,
            **summarize(rows),
            "tasks_with_known_result": scored,
            "tasks_solved": solved if scored else None,
            "tasks_solved_percent": 100 * solved / scored if scored else None,
        })
        if include_training:
            directory = experiment_paths(args.manifest, experiment["training_dir"])
            fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
            plot_loss(axis, directory, "Training loss", "training_loss.csv")
            plot_loss(axis, directory, "Validation loss", "validation_loss.csv")
            axis.set(title=name, xlabel="Optimizer step", ylabel="DPO loss")
            axis.legend()
            slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "experiment"
            # The index keeps distinct names that normalize to the same slug separate.
            fig.savefig(args.output_dir / f"loss_{index:02d}_{slug[:80]}.png", dpi=200)
            plt.close(fig)

    labels = [fill(name, width=32) for name in names]
    max_lines = max(label.count("\n") + 1 for label in labels)
    row_height = 0.22 * max_lines + 0.12
    positions = range(len(names))

    fig, axes = plt.subplots(
        3, 2, figsize=(13, max(8, 3 * (len(names) * row_height + 0.8))),
        sharey="row", layout="constrained",
    )
    fig.suptitle("Coordinator experiment comparison", fontsize=17, fontweight="bold")
    colors = plt.cm.tab10.colors
    palette = [colors[i % len(colors)] for i in range(len(names))]
    for axis, (key, title) in zip(axes.flat, (
        ("observed_valid_delegation_rate", "Attempts with an observed valid delegation"),
        ("delegation_recovery_rate", "Recovery after rejected delegation (within 2 steps)"),
        ("mean_steps", "Coordinator steps per attempt"),
        ("mean_tool_calls", "Tool calls per attempt"),
        ("mean_delegations", "Delegation calls per attempt"),
        ("median_first_valid_delegation_step", "Median first valid delegation step"),
    )):
        values = [row[key] for row in summaries]
        widths = [v if v is not None else 0 for v in values]
        axis.barh(positions, widths, color=palette, height=0.55, zorder=3)
        axis.set_title(fill(title, width=42), loc="left", fontweight="bold")
        axis.set_ylim(len(names) - 0.5, -0.5)
        axis.set_xlim(0, max(max(widths), 1) * 1.35)
        if key.endswith("_rate"):
            from matplotlib.ticker import PercentFormatter
            axis.xaxis.set_major_formatter(PercentFormatter(1))
            axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
        axis.grid(axis="x", alpha=0.18, zorder=0)
        axis.tick_params(axis="y", length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
        for idx, (value, width) in enumerate(zip(values, widths)):
            if value is None:
                label = "No eligible cases"
            elif key.endswith("_rate"):
                label = f"{value:.0%}"
            else:
                label = f"{value:.2f}"
            axis.annotate(label, (width, idx), xytext=(5, 0), textcoords="offset points",
                          va="center", fontsize=9)
    for axis in axes[:, 0]:
        axis.set_yticks(positions, labels, fontsize=9)
    fig.savefig(args.output_dir / "trace_comparison.png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(
        figsize=(max(9, 2.6 * len(names)), 4.8 + 0.19 * max_lines),
        layout="constrained",
    )
    values = [row["tasks_solved_percent"] or 0 for row in summaries]
    ax.bar(positions, values, color=palette, width=0.55, zorder=3)
    ax.set_xticks(positions, labels, fontsize=9)
    ax.set(title="SWE-bench tasks solved",
           ylabel="Percent of tasks with a known result", ylim=(0, 112))
    ax.set_yticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)])
    ax.grid(axis="y", alpha=0.18, zorder=0)
    for index, (value, row) in enumerate(zip(values, summaries)):
        total = row["tasks_with_known_result"]
        label = f'{row["tasks_solved"]}/{total} ({value:.1f}%)' if total else "No known results"
        ax.annotate(label, (index, value), xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom")
    fig.savefig(args.output_dir / "tasks_solved.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    write_csv(args.output_dir / "attempt_metrics.csv", attempts)
    write_csv(args.output_dir / "experiment_summary.csv", summaries)
    print(f"Saved plots and metrics to {args.output_dir}")


if __name__ == "__main__":
    main()
