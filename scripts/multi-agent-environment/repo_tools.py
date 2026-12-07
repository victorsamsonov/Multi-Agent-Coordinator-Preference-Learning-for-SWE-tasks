"""Read-only repository tools for the coordinator."""
import json
import os
from pathlib import Path
from typing import Literal

from pydantic import Field
from openhands.sdk.tool import (
    Action,
    Observation,
    ToolDefinition,
    ToolExecutor,
    register_tool,
)

ROOT = Path("/workspace/repo")


def resolve_path(path):
    resolved = (ROOT / path).resolve()
    relative = resolved.relative_to(ROOT.resolve())

    if ".git" in relative.parts:
        raise ValueError("Git internals are not available.")

    return resolved

class RepoObservation(Observation):
    """Result returned by the repository inspection tool."""
    pass

class RepoAction(Action):
    operation: Literal["list_files", "search_repo", "read_file"]
    path: str = "."
    query: str = ""
    start_line: int = Field(default=1, ge=1)
    end_line: int = Field(default=100, ge=1)


class RepoExecutor(ToolExecutor):
    def __call__(self, action, conversation=None):
        try:
            path = resolve_path(action.path)

            if action.operation == "list_files":
                result = []

                for item in sorted(path.iterdir()):
                    if item.name == ".git" or item.is_symlink():
                        continue

                    result.append(
                        item.name + ("/" if item.is_dir() else "")
                    )

                    if len(result) >= 200:
                        break

            elif action.operation == "read_file":
                if not path.is_file() or path.stat().st_size > 50_000_000:
                    raise ValueError("Choose a regular file smaller than 50 MB.")

                if not (
                    action.start_line <= action.end_line
                    and action.end_line - action.start_line < 200
                ):
                    raise ValueError("Read at most 200 lines per call.")

                result = []

                with path.open(encoding="utf-8", errors="replace") as file:
                    for number, line in enumerate(file, 1):
                        if number > action.end_line:
                            break

                        if number >= action.start_line:
                            result.append(
                                f"{number}: {line.rstrip()[:1000]}"
                            )

            else:
                if not action.query or len(action.query) > 500:
                    raise ValueError("Provide a query of 1–500 characters.")

                if not path.is_dir():
                    raise ValueError("Search path must be a directory.")

                result = []
                visited = 0

                for directory, directories, files in os.walk(
                    path, followlinks=False
                ):
                    directories[:] = sorted(
                        name for name in directories
                        if name not in {
                            ".git", ".venv", "venv", "__pycache__",
                            "node_modules", ".pytest_cache",
                        }
                        and not Path(directory, name).is_symlink()
                    )

                    for name in sorted(files):
                        visited += 1
                        candidate = Path(directory, name)

                        if visited > 10_000:
                            break

                        if candidate.is_symlink():
                            continue

                        try:
                            candidate = resolve_path(str(candidate))

                            if (
                                not candidate.is_file()
                                or candidate.stat().st_size > 1_000_000
                            ):
                                continue

                            with candidate.open(encoding="utf-8") as file:
                                for number, line in enumerate(file, 1):
                                    if action.query in line:
                                        result.append({
                                            "path": str(
                                                candidate.relative_to(ROOT)
                                            ),
                                            "line": number,
                                            "text": line.rstrip()[:500],
                                        })

                                    if len(result) >= 50:
                                        break

                        except (OSError, UnicodeError, ValueError):
                            continue

                        if len(result) >= 50:
                            break

                    if len(result) >= 50 or visited > 10_000:
                        break

            text = json.dumps(result, ensure_ascii=False)

            if len(text) > 16_000:
                text = text[:16_000] + "\n[truncated]"

            return RepoObservation.from_text(text)

        except Exception as error:
            return RepoObservation.from_text(str(error), is_error=True)


class RepoInspectTool(ToolDefinition[RepoAction, RepoObservation]):
    @classmethod
    def create(cls, conv_state):
        return [
            cls(
                description=(
                    "Inspect /workspace/repo without editing files. "
                    "Use list_files, search_repo (literal, case-sensitive), "
                    "or read_file (up to 200 lines)."
                ),
                action_type=RepoAction,
                observation_type=RepoObservation,
                executor=RepoExecutor(),
            )
        ]


register_tool(RepoInspectTool.name, RepoInspectTool)