# I acknowledge the use of AI to guide the implementation of this .py file
"""Prepare a SWE-bench Python environment in an existing task container.

Host requirements for automatic recipes:
  - A Python interpreter with swebench==4.1.0 or compatible recipe APIs.
  - huggingface_hub and pyarrow if the task CSV has no version column.

Only environment metadata is read from the dataset. Reference patches,
test patches, grading scripts, and expected test outcomes are not consumed.
This adapts official recipes to an existing Debian/Ubuntu container.
Final grading remains separate.
"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys


CONDA_ROOT = "/opt/miniconda3"
SETUP_VERSION = 2

# Import names differ from repository names.
# These checks verify installations; they do not choose package versions.
# These imports are used to check that the project is usable after setup.
REPO_IMPORTS = {
    "django/django": ["django"],
    "sympy/sympy": ["sympy"],
    "scikit-learn/scikit-learn": ["numpy", "scipy", "sklearn"],
    "matplotlib/matplotlib": ["numpy", "matplotlib"],
    "astropy/astropy": ["numpy", "astropy"],
    "pydata/xarray": ["numpy", "pandas", "xarray"],
    "pandas-dev/pandas": ["numpy", "pandas"],
    "pylint-dev/pylint": ["pylint"],
    "pylint-dev/astroid": ["astroid"],
    "psf/requests": ["requests"],
    "pallets/flask": ["flask"],
    "pytest-dev/pytest": ["pytest"],
    "sphinx-doc/sphinx": ["sphinx"],
    "mwaskom/seaborn": ["numpy", "pandas", "matplotlib", "seaborn"],
    "sqlfluff/sqlfluff": ["sqlfluff"],
    "pydicom/pydicom": ["pydicom"],
    "marshmallow-code/marshmallow": ["marshmallow"],
    "pyvista/pyvista": ["pyvista"],
    "pvlib/pvlib-python": ["pvlib"],
    "pydantic/pydantic": ["pydantic"],
    "psf/black": ["black"],
}

# setup.sh runs this helper before and after installation and pre-test setup.
# It compares exported variables and writes only the differences to environment.sh.
# For example, if a setup command exports DJANGO_SETTINGS_MODULE, the runner
# can restore it in a new shell without reinstalling anything. If setup unsets
# a variable, the runner unsets it too. Shell bookkeeping such as PWD is ignored.
# The helper uses older Python syntax because setup runs it with the task's
# Conda interpreter, and some benchmark tasks pin old Python versions.
ENV_CAPTURE_SCRIPT = '''import json
import os
import re
import shlex
import sys

mode, snapshot = sys.argv[1:3]

if mode == "before":
    with open(snapshot, "w") as file:
        json.dump(dict(os.environ), file)
else:
    with open(snapshot) as file:
        before = json.load(file)

    after = dict(os.environ)
    ignored = {"_", "PWD", "OLDPWD", "SHLVL"}
    lines = ["# Exported variables changed by this task's setup recipe."]

    for key in sorted(set(before) | set(after)):
        if key in ignored or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
            continue

        if key not in after:
            lines.append("unset " + key)
        elif before.get(key) != after[key]:
            lines.append("export " + key + "=" + shlex.quote(after[key]))

    with open(sys.argv[3], "w") as file:
        file.write("\\n".join(lines) + "\\n")
'''

METADATA_COLUMNS = (
    "instance_id",
    "repo",
    "base_commit",
    "version",
    "environment_setup_commit",
)


def run_container(container, argv, *, root=False, input=None, capture=False):
    # Commands start in the checked-out repository. Use root only when requested.
    # Keep stdin open when sending a generated file or other input into Docker.
    command = ["docker", "exec"]

    if input is not None:
        command.append("-i")

    if root:
        command.extend(["--user", "0"])

    command.extend(["-w", "/workspace/repo", container, *argv])

    return subprocess.run(
        command,
        input=input,
        text=True,
        check=True,
        stdout=subprocess.PIPE if capture else None,
    )


def check_container(container, task):
    info = json.loads(
        subprocess.check_output(
            ["docker", "inspect", container],
            text=True,
        )
    )[0]

    # Refuse a stopped or unrelated container, or one with mounted directories.
    # This keeps setup from writing through a mount into host files.
    labels = info["Config"].get("Labels") or {}

    if (
        not info["State"]["Running"]
        or info.get("Mounts")
        or labels.get("cs329h.task-container") != task["instance_id"]
    ):
        raise ValueError(
            "Expected the labeled running task container without mounts."
        )

    return info


def resolve_metadata(task, dataset, split, revision=None):
    """Read setup columns without loading patch or test columns."""
    clean = {
        key: task[key]
        for key in METADATA_COLUMNS
        if task.get(key)
    }

    # A version in the task metadata is enough to select the recipe locally.
    # Otherwise read the matching dataset row to fill in the version.
    if clean.get("version"):
        return clean

    try:
        from huggingface_hub import HfApi, hf_hub_download
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError(
            "Task CSV needs a version column, or install huggingface_hub "
            "and pyarrow in the host environment for metadata-only lookup."
        ) from error

    api = HfApi()
    # Use the same dataset revision to find and download the split files.
    commit = api.dataset_info(dataset, revision=revision).sha

    files = [
        name
        for name in api.list_repo_files(
            dataset,
            repo_type="dataset",
            revision=commit,
        )
        if name.endswith(".parquet")
        and (
            Path(name).name.startswith(split + "-")
            or split in Path(name).parts
            or Path(name).stem == split
        )
    ]

    matches = []

    for name in files:
        path = hf_hub_download(
            dataset,
            name,
            repo_type="dataset",
            revision=commit,
        )

        parquet = pq.ParquetFile(path)

        columns = [
            key
            for key in METADATA_COLUMNS
            if key in parquet.schema_arrow.names
        ]

        # Read only setup columns and look for this task ID.
        for batch in parquet.iter_batches(columns=columns):
            matches.extend(
                row
                for row in batch.to_pylist()
                if row.get("instance_id") == task["instance_id"]
            )

    if len(matches) != 1:
        raise ValueError(
            f"Expected one setup metadata row for {task['instance_id']}; "
            f"found {len(matches)}. Supply version in your CSV "
            "or --env-version."
        )

    row = {
        key: value
        for key, value in matches[0].items()
        if value
    }

    for key in ("repo", "base_commit"):
        if row.get(key) != task.get(key):
            raise ValueError(f"Environment metadata mismatch: {key}.")

    if not row.get("version"):
        raise ValueError("Environment metadata has no version.")

    row["metadata_source"] = {
        "dataset": dataset,
        "split": split,
        "revision": commit,
    }

    return row


def export_recipe(task, env_name):
    """Select the repository/version recipe and instance environment."""
    try:
        # Importing the recipes
        from swebench.harness.constants import (
            MAP_REPO_VERSION_TO_SPECS,
            MAP_REPO_TO_INSTALL,
        )
        from swebench.harness.test_spec.python import (
            make_env_script_list_py,
        )
    except ImportError as error:
        raise RuntimeError(
            "Recipe APIs unavailable. Point --env-recipe-python at a "
            "host venv with swebench==4.1.0, or provide --env-profile."
        ) from error

    repo = task["repo"]
    version = str(task["version"])

    try:
        specs = MAP_REPO_VERSION_TO_SPECS[repo][version]
    except KeyError as error:
        raise ValueError(
            f"No Python setup recipe for {repo}, version {version}."
        ) from error

    # SWE-bench can use an instance-specific cached Conda environment here.
    env_commands = make_env_script_list_py(task, specs, env_name)

    # Apply repository-wide install steps first, then the version-specific steps.
    # Pre-test setup is kept separate so it runs after the project is installed.
    install_commands = []

    if repo in MAP_REPO_TO_INSTALL:
        install_commands.append(MAP_REPO_TO_INSTALL[repo])

    install_commands.extend(specs.get("pre_install", []))

    if specs.get("install"):
        install_commands.append(specs["install"])

    return {
        "source": "swebench_repository_version_recipe",
        "recipe_package_version": importlib.metadata.version("swebench"),
        "python_version": str(specs["python"]),
        "repo": repo,
        "version": version,
        "instance_id": task["instance_id"],
        "environment_commands": env_commands,
        "install_commands": install_commands,
        # Run official pre-test preparation once, then preserve its exports.
        "setup_commands": list(specs.get("eval_commands", [])),
        "runtime_commands": [],
        "test_command": specs.get("test_cmd"),
        "system_packages": [],
        "import_checks": REPO_IMPORTS.get(repo, []),
        "verification_commands": [],
    }


def validate_profile(profile):
    for key in (
        "environment_commands",
        "install_commands",
        "setup_commands",
        "runtime_commands",
        "verification_commands",
        "system_packages",
        "import_checks",
    ):
        # Missing optional steps mean there is nothing to run for that category.
        value = profile.setdefault(key, [])

        if not isinstance(value, list) or not all(
            isinstance(item, str) for item in value
        ):
            raise ValueError(
                f"Profile {key} must be a list of strings."
            )

    if (
        not profile.get("test_command")
        or not isinstance(profile["test_command"], str)
    ):
        raise ValueError("Profile needs a nonempty test_command string.")

    if not profile.get("python_version"):
        raise ValueError("Profile needs python_version.")

    for package in profile["system_packages"]:
        if not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9.+:=-]*",
            package,
        ):
            raise ValueError(
                f"Invalid system package name: {package}"
            )

    return profile


def load_recipe(task, env_name, recipe_python, profile_path=None):
    if profile_path:
        profile = json.loads(
            Path(profile_path).read_text(encoding="utf-8")
        )

        for key in ("repo", "version", "instance_id"):
            if (
                key in profile
                and str(profile[key]) != str(task.get(key))
            ):
                raise ValueError(
                    f"Profile does not match task {key}."
                )

        profile["source"] = "explicit_profile"

    else:
        # Read the recipe with the Python interpreter that has SWE-bench installed.
        result = subprocess.run(
            [
                str(recipe_python),
                str(Path(__file__).resolve()),
                "--export-recipe",
            ],
            input=json.dumps({
                "task": task,
                "env_name": env_name,
            }),
            text=True,
            capture_output=True,
        )

        if result.returncode:
            raise RuntimeError(result.stderr or result.stdout)

        profile = json.loads(result.stdout)

    # Explicit profiles can override the default import checks.
    profile.setdefault(
        "import_checks",
        REPO_IMPORTS.get(task["repo"], []),
    )

    return validate_profile(profile)


def adapt_command(command, runtime):
    # Replace complete recipe path roots, not names such as /testbed-data.
    for old, new in (
        ("/testbed", "/workspace/repo"),
        ("/root", runtime),
    ):
        command = re.sub(
            re.escape(old) + r"""(?=/|[\s"';)]|$)""",
            lambda match: new,
            command,
        )

    return (
        command
        .replace("${HOME}/", runtime + "/")
        .replace("$HOME/", runtime + "/")
    )


def build_task_scripts(recipe, runtime, env_name):
    quote = shlex.quote
    capture = f"{runtime}/capture_env.py"
    snapshot = f"{runtime}/environment-before.json"
    exports = f"{runtime}/environment.sh"

    # Use the same Conda activation for setup and for later task commands.
    activate = [
        f"source {CONDA_ROOT}/etc/profile.d/conda.sh",
        f"conda activate {quote(env_name)}",
    ]

    # Create the environment, activate it, then install and prepare the repository.
    # Capture exports after activation so only the install and setup changes are saved.
    setup = [
        "#!/usr/bin/env bash",
        # Conda hooks may legitimately reference unset variables.
        "set -Ee -o pipefail",
        "set +u",
        (
            "trap 'rc=$?; "
            'echo "Setup failed at line $LINENO (exit $rc)" >&2; '
            "exit $rc' ERR"
        ),
        f"cd {quote(runtime)}",
        *[
            adapt_command(command, runtime)
            for command in recipe["environment_commands"]
        ],
        *activate,
        "cd /workspace/repo",
        f"python {quote(capture)} before {quote(snapshot)}",
        *[
            adapt_command(command, runtime)
            for command in recipe["install_commands"]
        ],
        *[
            adapt_command(command, runtime)
            for command in recipe["setup_commands"]
        ],
        # Save environment changes without repeating privileged setup.
        (
            f"python {quote(capture)} after "
            f"{quote(snapshot)} {quote(exports)}"
        ),
        f"rm -f {quote(snapshot)}",
    ]

    # Restore the setup environment before running each agent command.
    runner = [
        "#!/usr/bin/env bash",
        "set -e -o pipefail",
        "set +u",
        *activate,
        # Each invocation starts in a new shell, so it must load the saved exports.
        f"source {quote(exports)}",
        "cd /workspace/repo",
        # Profiles can provide initialization needed on every invocation.
        *[
            adapt_command(command, runtime)
            for command in recipe["runtime_commands"]
        ],
        'exec "$@"',
    ]

    verify = [
        "#!/usr/bin/env bash",
        "set -e -o pipefail",
        "set +u",
        *[
            adapt_command(command, runtime)
            for command in recipe["verification_commands"]
        ],
    ]

    return {
        "setup.sh": "\n".join(setup) + "\n",
        "run": "\n".join(runner) + "\n",
        "verify.sh": "\n".join(verify) + "\n",
        "capture_env.py": ENV_CAPTURE_SCRIPT,
        "bootstrap.sh": bootstrap_script(recipe["system_packages"]),
        "recipe.json": json.dumps(recipe, indent=2) + "\n",
    }


def run_logged_script(container, runtime, filename, *, runner=None):
    script = f"{runtime}/{filename}"
    log = f"{runtime}/{Path(filename).stem}.log"

    # Verification uses the task environment; bootstrap and setup run directly.
    argv = (
        [runner, "bash", script]
        if runner
        else ["bash", script]
    )

    try:
        run_container(
            container,
            [
                "bash",
                "-c",
                (
                    'set -o pipefail; '
                    'log=$1; shift; "$@" 2>&1 | tee "$log"'
                ),
                "bash",
                log,
                *argv,
            ],
            root=runner is None,
        )

    # Include the end of the setup log in the error.
    except subprocess.CalledProcessError as error:
        tail = run_container(
            container,
            ["tail", "-n", "50", log],
            capture=True,
        ).stdout

        raise RuntimeError(
            f"Task environment failed during {filename}. "
            f"Log: {log}\n{tail[-8000:]}"
        ) from error


def verify_environment(container, execution):
    # Check the selected interpreter and this repository's imports.
    code = (
        "import importlib, os, sys; "
        f"expected = {execution['python']!r}; "
        "assert os.path.realpath(sys.executable) == "
        "os.path.realpath(expected), "
        "'Runner selected the wrong Python: ' + sys.executable; "
        "print('Project Python:', sys.executable); "
        "print(sys.version); "
        f"modules = {execution['setup_recipe'].get('import_checks', [])!r}; "
        "[(print('Importing:', name), importlib.import_module(name)) "
        "for name in modules]"
    )

    run_container(
        container,
        [execution["runner"], "python", "-u", "-c", code],
    )


def check_repository_unchanged(container):
    # Compare tracked files with the starting commit, including staged changes.
    # Stop if setup edited them so those edits cannot be mistaken for the agent's fix.
    # This check does not detect newly created untracked files.
    diff = run_container(
        container,
        ["git", "diff", "HEAD", "--"],
        capture=True,
    ).stdout

    if diff:
        raise RuntimeError(
            "Setup changed tracked repository files. "
            "No ready marker was written. "
            "Review setup.sh and use a fresh container/profile; "
            "setup changes must not be exported as an agent patch."
        )


def bootstrap_script(packages):
    # Shared bootstrap only. Project dependencies come from its own recipe.
    package_args = " ".join(
        shlex.quote(package)
        for package in packages
    )

    return f"""set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

apt-get update

apt-get install -y --no-install-recommends \\
  ca-certificates curl git build-essential libffi-dev libtiff-dev \\
  locales locales-all tzdata {package_args}

git config --system --add safe.directory /workspace/repo

if [ ! -x /opt/miniconda3/bin/conda ]; then
    case "$(uname -m)" in
      x86_64) conda_arch=x86_64 ;;
      aarch64) conda_arch=aarch64 ;;
      *) echo 'Unsupported architecture' >&2; exit 1 ;;
    esac

    installer=/workspace/runtime/miniconda-installer.sh

    curl --fail --location --retry 3 \\
      "https://repo.anaconda.com/miniconda/Miniconda3-py312_24.1.2-0-Linux-${{conda_arch}}.sh" \\
      --output "$installer"

    bash "$installer" -b -p /opt/miniconda3
    rm "$installer"

    /opt/miniconda3/bin/conda config --system --append channels conda-forge
fi
"""


def prepare_environment(
    container,
    task,
    *,
    skip=False,
    profile_path=None,
    recipe_python=None,
    version=None,
    metadata_dataset="princeton-nlp/SWE-bench_Lite",
    metadata_split="dev",
    metadata_revision=None,
):
    """Return execution settings; skip validates an existing marker."""
    info = check_container(container, task)
    instance = task["instance_id"]

    if not re.fullmatch(
        r"[A-Za-z0-9_-][A-Za-z0-9_.-]*",
        instance,
    ):
        raise ValueError("Invalid instance_id.")

    runtime = f"/workspace/runtime/task-environments/{instance}"
    marker = f"{runtime}/execution.json"

    # A container may already have a record written by a successful setup.
    existing = run_container(
        container,
        [
            "bash",
            "-c",
            'if [ -f "$1" ]; then cat "$1"; fi',
            "bash",
            marker,
        ],
        capture=True,
    ).stdout.strip()

    # Skip installation only if the saved environment belongs to this task and still works.
    if skip:
        if not existing:
            raise ValueError(
                "--skip-task-setup needs an existing execution.json marker."
            )

        execution = json.loads(existing)

        for key in ("instance_id", "repo", "base_commit"):
            if execution.get(key) != task.get(key):
                raise ValueError(
                    f"Existing task environment mismatch: {key}."
                )

        if not execution.get("environment_ready"):
            raise ValueError("Existing environment is not ready.")

        verify_environment(container, execution)
        return execution

    metadata = dict(task)

    if version:
        metadata["version"] = version

    if profile_path:
        profile = json.loads(
            Path(profile_path).read_text(encoding="utf-8")
        )

        if not metadata.get("version"):
            metadata["version"] = profile.get("version", "explicit")

    else:
        metadata = resolve_metadata(
            metadata,
            metadata_dataset,
            metadata_split,
            metadata_revision,
        )

    # Each container has its own separate testbed environment.
    env_name = "testbed"

    recipe = load_recipe(
        metadata,
        env_name,
        recipe_python or sys.executable,
        profile_path,
    )

    print(
        f"Environment recipe: {metadata['repo']} "
        f"version {metadata['version']} "
        f"for {instance} ({recipe['source']})",
        flush=True,
    )

    # Reuse an environment only if the task, recipe, image, and setup version match.
    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "task": metadata,
                "recipe": recipe,
                "image": info["Image"],
                "bootstrap_version": SETUP_VERSION,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()

    # Normal reuse checks the fingerprint too. A mismatch needs a fresh container.
    if existing:
        execution = json.loads(existing)

        if execution.get("fingerprint") != fingerprint:
            raise ValueError(
                "Setup recipe changed. Use a fresh task container."
            )

        verify_environment(container, execution)
        return execution

    # Keep setup separate from agent edits.
    status = run_container(
        container,
        [
            "git",
            "status",
            "--porcelain",
            "--untracked-files=normal",
        ],
        capture=True,
    ).stdout

    if status.strip():
        raise ValueError(
            "Environment setup requires a clean checkout. "
            "Use a fresh container."
        )

    run_container(container, ["mkdir", "-p", runtime])

    scripts = build_task_scripts(recipe, runtime, env_name)

    for name, text in scripts.items():
        run_container(
            container,
            ["tee", f"{runtime}/{name}"],
            root=True,
            input=text,
            capture=True,
        )

        # Catch malformed shell scripts before installing anything.
        if name.endswith(".sh") or name == "run":
            run_container(
                container,
                ["bash", "-n", f"{runtime}/{name}"],
            )

    runner = f"{runtime}/run"

    run_container(
        container,
        ["chmod", "755", runner],
        root=True,
    )

    # Prepare shared dependencies first, then install the project.
    run_logged_script(container, runtime, "bootstrap.sh")
    run_logged_script(container, runtime, "setup.sh")
    check_repository_unchanged(container)

    # Give build artifacts back to the user running worker commands.
    uid = run_container(
        container,
        ["id", "-u"],
        capture=True,
    ).stdout.strip()

    gid = run_container(
        container,
        ["id", "-g"],
        capture=True,
    ).stdout.strip()

    run_container(
        container,
        ["chown", "-R", f"{uid}:{gid}", "/workspace/repo"],
        root=True,
    )

    # Return the exact interpreter, runner, and test command the agent should use.
    execution = {
        "environment_ready": False,
        "setup_version": SETUP_VERSION,
        "instance_id": instance,
        "repo": task["repo"],
        "base_commit": task["base_commit"],
        "version": metadata["version"],
        "repo_dir": "/workspace/repo",
        "python": f"{CONDA_ROOT}/envs/{env_name}/bin/python",
        "runner": runner,
        "test_command": (
            f"{shlex.quote(runner)} bash -c "
            f"{shlex.quote(recipe['test_command'])}"
        ),
        "test_command_inside_environment": recipe["test_command"],
        "python_command": f"{shlex.quote(runner)} python",
        "fingerprint": fingerprint,
        "image_id": info["Image"],
        "setup_recipe": recipe,
        "metadata": metadata,
        "verification": {
            "python_interpreter": True,
            "import_checks": recipe["import_checks"],
            "profile_commands": recipe["verification_commands"],
            "benchmark_tests_run": False,
        },
    }

    # Write the ready marker only after verification succeeds.
    verify_environment(container, execution)

    run_logged_script(
        container,
        runtime,
        "verify.sh",
        runner=runner,
    )

    check_repository_unchanged(container)
    execution["environment_ready"] = True

    run_container(
        container,
        ["tee", marker],
        root=True,
        input=json.dumps(execution, indent=2),
        capture=True,
    )

    return execution


def main():
    # Return recipe data to the parent process without running setup.
    if sys.argv[1:] == ["--export-recipe"]:
        payload = json.load(sys.stdin)

        print(json.dumps(
            export_recipe(payload["task"], payload["env_name"])
        ))
        return

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument(
        "--task-json",
        type=Path,
        required=True,
        help=(
            "Setup metadata only: "
            "instance_id, repo, base_commit, version."
        ),
    )
    parser.add_argument("--recipe-python", default=sys.executable)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--skip", action="store_true")
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    state = json.loads(args.state.read_text(encoding="utf-8"))
    task = json.loads(args.task_json.read_text(encoding="utf-8"))

    for key in ("instance_id", "base_commit"):
        if state[key] != task[key]:
            parser.error(f"State/task mismatch: {key}.")

    execution = prepare_environment(
        state["container"],
        task,
        skip=args.skip,
        recipe_python=args.recipe_python,
        profile_path=args.profile,
    )

    args.output.write_text(
        json.dumps(execution, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()