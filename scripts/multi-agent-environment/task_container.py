#!/usr/bin/env python3
"""Host-side container lifecycle. All repository commands execute in Docker."""
import argparse
import json
import os
from pathlib import Path
import secrets
import re
import tarfile
import subprocess
import tempfile
import time
import urllib.request
import uuid

LABEL = "cs329h.task-container"
ROOT = "/workspace/repo"
TIMEOUT_TIME_CONTAINER = 2

def run(argv, **kwargs):
    return subprocess.run(argv, check=True, **kwargs)


def output(argv):
    return subprocess.check_output(argv, text=True).strip()


def run_inside_container(name, argv, **kwargs):
    return run(["docker", "exec", "-w", ROOT, name, *argv], **kwargs)


def write_state(path, state):
    # Credentials are stored locally; never put this file inside the task repo.
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(state, f, indent=2)


def load_state(path):
    # Check that the state file points to the right container.
    state = json.loads(path.read_text())
    info = json.loads(output(["docker", "inspect", state["container"]]))[0]
    if info["Config"]["Labels"].get(LABEL) != state["instance_id"]:
        raise RuntimeError("Container label does not match this task.")
    if state.get("container_prefix") and (
        info["Config"]["Labels"].get("cs329h.container-prefix")
        != state["container_prefix"]
    ):
        raise RuntimeError("Container prefix does not match this state.")
    return state


def check_sha_consistency(worktree, base_commit):
    # Simply ensure we are wokring on the right commit
    sha = output(["git", "-C", str(worktree), "rev-parse", "HEAD"])
    expected = output([
        "git", "-C", str(worktree), "rev-parse", base_commit + "^{commit}"
    ])
    if sha != expected:
        raise RuntimeError("Worktree HEAD does not match base")
    return sha


def create_rand_container_metadata(prefix="swe_train"):
    # Docker container metadata 
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", prefix):
        raise ValueError("Invalid container prefix")
    name = prefix + "_" + uuid.uuid4().hex[:12]
    api_key = secrets.token_hex(32)
    state = None
    return name, api_key, state


def start(args):
    args.state.parent.mkdir(parents=True, exist_ok=True)
    if args.state.exists():
        raise FileExistsError(f"State exists: {args.state}; use a new attempt path.")

    # Start from the exact commit specified by the benchmark.
    worktree = args.worktree.resolve(strict=True)
    sha = check_sha_consistency(worktree, args.base_commit)
    if output(["git", "-C", str(worktree), "status", "--porcelain",
               "--untracked-files=all"]):
        raise RuntimeError("Worktree must be clean, including untracked files.")
    image_info = json.loads(output(["docker", "image", "inspect", args.image]))[0]
    prefix = os.environ.get("CONTAINER_PREFIX", "swe_train")
    name, api_key, state = create_rand_container_metadata(prefix)
    try:
        with tempfile.TemporaryDirectory(prefix="swe-task-") as temp:
            temp = Path(temp)
            archive = temp / "repo.tar"
            # Copy the committed files without mounting the host worktree.
            run(["git", "-C", str(worktree), "archive", "--format=tar",
                 "-o", str(archive), sha])
            # Make sure the archive includes every tracked file.
            tracked = subprocess.check_output(
                ["git", "-C", str(worktree), "ls-files", "-z"]
            ).decode().split("\0")
            with tarfile.open(archive) as tf:
                archived = {member.name.rstrip("/") for member in tf.getmembers()}
            missing = [path for path in tracked if path and path not in archived]
            if missing:
                raise RuntimeError(f"Archive omitted tracked files: {missing[:5]}")
            if ".gitmodules" in tracked:
                raise RuntimeError("Submodules require explicit setup; not supported here.")
            env_file = temp / "server.env"
            env_file.write_text(
                f"OH_SESSION_API_KEYS_0={api_key}\n"
                f"OH_SECRET_KEY={secrets.token_hex(32)}\n"
            )
            env_file.chmod(0o600)

            # Keep the container running while copy files and start OpenHands.
            run(["docker", "run", "-d", "--name", name,
                 "--label", f"{LABEL}={args.instance_id}",
                 "--label", f"cs329h.container-prefix={prefix}",
                 "--init", "--cap-drop=ALL",
                 "--cap-add", "SETUID",
                 "--cap-add", "SETGID",
                 "--cap-add", "CHOWN",
                 "--cap-add", "DAC_OVERRIDE",
                 "--cap-add", "FOWNER",
                 "--security-opt=no-new-privileges:true",
                 "--pids-limit=512", "--memory", args.memory,
                 "--cpus", str(args.cpus),
                 "--env-file", str(env_file),
                 "-p", f"127.0.0.1:{args.port}:8000",
                 "--entrypoint", "sleep", args.image, "infinity"],
                stdout=subprocess.DEVNULL)
            run(["docker", "cp", str(archive), f"{name}:/tmp/repo.tar"])
        run_inside_container(name, ["tar", "-xf", "/tmp/repo.tar", "-C", ROOT])
        run_inside_container(name, ["rm", "/tmp/repo.tar"])

        # Create a local starting commit so we can diff agent changes later.
        run_inside_container(name, ["git", "init", "-q"])
        run_inside_container(name, ["git", "config", "user.name", "SWE task"])
        run_inside_container(name, ["git", "config", "user.email", "task@localhost"])
        run_inside_container(name, ["git", "add", "-f", "-A"])
        run_inside_container(name, ["git", "commit", "-qm", "Task starting snapshot"])
        baseline = output(["docker", "exec", "-w", ROOT, name,
                           "git", "rev-parse", "HEAD"])
        run(["docker", "exec", "-d", "-w", "/workspace/runtime", name,
             "sh", "-c",
             "exec /opt/openhands/bin/python -m openhands.agent_server "
             "--host 0.0.0.0 --port 8000 > /tmp/agent-server.log 2>&1"])
        state = {
            "instance_id": args.instance_id, "base_commit": sha,
            "container": name, "image_id": image_info["Id"],
            "container_prefix": prefix,
            "workspace": ROOT, "baseline": baseline,
            "host": f"http://127.0.0.1:{args.port}", "api_key": api_key,
        }

        # Save the state only after the server responds successfully.
        deadline = time.monotonic() + 120
        while True:
            try:
                with urllib.request.urlopen(state["host"] + "/health", timeout=TIMEOUT_TIME_CONTAINER) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            if time.monotonic() > deadline:
                run_inside_container(name, ["cat", "/tmp/agent-server.log"])
                raise RuntimeError("Agent server did not become healthy.")
            time.sleep(1)
        write_state(args.state, state)
        print(f"Ready: {name}\nRepository: {ROOT}\nState: {args.state}")
        print("The source worktree has not been modified.")
    except BaseException:
        # Try to remove the container if startup fails.
        subprocess.run(["docker", "rm", "-f", name],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        raise

# Export essentially generates a patch that we can then use as input for the
# SWE-bench evaluator to determine if the task was properly solved.
def export(args):
    state = load_state(args.state)
    name = state["container"]
    args.output.mkdir(parents=True, exist_ok=True)
    # Stage changes without adding .env files or new ignored files.
    run_inside_container(name, ["git", "add", "-A", "--", ".",
                  ":(exclude).env", ":(exclude)**/.env",
                  ":(exclude).env.*", ":(exclude)**/.env.*"])
    # Diff against the starting commit to include changes the agents committed.
    patch = subprocess.check_output(
        ["docker", "exec", "-w", ROOT, name,
         "git", "diff", "--cached", "--binary", state["baseline"]])
    (args.output / "patch.diff").write_bytes(patch)
    prediction = {
        "instance_id": state["instance_id"],
        "model_name_or_path": args.model_name,
        "model_patch": patch.decode("utf-8"),
    }
    (args.output / "prediction.jsonl").write_text(json.dumps(prediction) + "\n")
    provenance = {k: v for k, v in state.items() if k != "api_key"}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print(f"Exported {len(patch)} patch bytes to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("start")
    p.add_argument("--worktree", type=Path, required=True)
    p.add_argument("--instance-id", required=True)
    p.add_argument("--base-commit", required=True)
    p.add_argument("--image", default="cs329h-openhands:1.58.1")
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--port", type=int, default=18000)
    p.add_argument("--memory", default="4g")
    p.add_argument("--cpus", type=float, default=2)
    p.set_defaults(fn=start)
    p = sub.add_parser("export")
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model-name", default="coordinator-pilot")
    p.set_defaults(fn=export)
    p = sub.add_parser("stop")
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--discard", action="store_true",
                   help="Required acknowledgment: removes unexported container data.")
    def stop(args):
        if not args.discard:
            parser.error("Export patch/traces first, then use --discard.")
        state = load_state(args.state)
        run(["docker", "rm", "-f", state["container"]])
        args.state.unlink()
    p.set_defaults(fn=stop)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()