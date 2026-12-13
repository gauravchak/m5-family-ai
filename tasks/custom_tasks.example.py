"""Copy this file to `tasks/custom_tasks.py` (gitignored!) to benchmark and optimize your harness on your own repos."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

from harness_lab.sandbox import TaskSpec

PY_BIN = os.environ.get("HARNESS_PYTHON", sys.executable)


def _verify_example_repo(repo_dir: pathlib.Path, python_bin: str, env: dict[str, str]) -> tuple[bool, str, dict]:
    proc = subprocess.run(
        [python_bin, "-m", "pytest", "-q"],
        cwd=repo_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return proc.returncode == 0, (proc.stdout + proc.stderr)[-1500:], {"returncode": proc.returncode}


def get_tasks() -> list[TaskSpec]:
    """Return your local repo evaluation tasks (kept in gitignored `tasks/custom_tasks.py`)."""
    my_repo = pathlib.Path.home() / "code" / "your-repo"
    if not my_repo.exists():
        return []
    return [
        TaskSpec(
            task_id="custom_example_fix",
            tier="custom",
            split="dev",
            category="coding",
            title="Fix failing assertion in example repo",
            ml_check=False,
            repo_path=my_repo,
            python_bin=PY_BIN,
            prompt="Inspect tests/ and fix the failing assertion cleanly. Run pytest to verify.",
            verify_fn=_verify_example_repo,
        )
    ]
