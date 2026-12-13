"""Isolated disposable sandboxes (git worktrees & temp dirs) for eval tasks."""

from __future__ import annotations

import contextlib
import os
import pathlib
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, field
from typing import Callable, Iterator


@dataclass
class TaskSpec:
    task_id: str
    tier: str  # "public" | "research" | "custom"
    split: str  # "dev" | "heldout"
    category: str  # "coding" | "ml_experiment" | "ml_bug_trap"
    title: str
    prompt: str
    repo_path: pathlib.Path | None  # None for self-contained public tasks
    python_bin: str
    setup_fn: Callable[[pathlib.Path], None] | None = None
    verify_fn: Callable[[pathlib.Path, str, dict[str, str]], tuple[bool, str, dict]] | None = None
    extra_pythonpath_rel: tuple[str, ...] = (".",)
    ml_check: bool = False
    tags: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class SandboxHandle:
    workdir: pathlib.Path
    repo_path: pathlib.Path | None
    extra_env: dict[str, str]

    def git_diff(self) -> str:
        if self.repo_path is None:
            return ""
        # Stage all edits (including newly created files) strictly inside this disposable worktree.
        subprocess.run(
            ["git", "add", "-A"],
            cwd=str(self.workdir),
            capture_output=True,
            text=True,
            check=False,
        )
        untracked = subprocess.run(
            ["git", "status", "--short"],
            cwd=str(self.workdir),
            capture_output=True,
            text=True,
            check=False,
        )
        proc = subprocess.run(
            ["git", "diff", "--cached", "--binary"],
            cwd=str(self.workdir),
            capture_output=True,
            text=True,
            check=False,
        )
        return f"# git status --short\n{untracked.stdout}\n# git diff\n{proc.stdout}"


@contextlib.contextmanager
def open_sandbox(task: TaskSpec) -> Iterator[SandboxHandle]:
    """Create a completely isolated sandbox for ``task`` and tear it down cleanly."""
    base_tmp = pathlib.Path(tempfile.mkdtemp(prefix=f"hlab_{task.task_id}_"))
    workdir = base_tmp / "work"
    created_worktree = False
    try:
        if task.repo_path is not None:
            repo = task.repo_path.resolve()
            proc = subprocess.run(
                ["git", "worktree", "add", "--detach", str(workdir), "HEAD"],
                cwd=str(repo),
                capture_output=True,
                text=True,
                check=True,
            )
            _ = proc
            created_worktree = True
        else:
            workdir.mkdir(parents=True, exist_ok=True)

        if task.setup_fn is not None:
            task.setup_fn(workdir)

        # Ensure imports resolve strictly from the sandbox worktree first
        pp_entries = [str((workdir / rel).resolve()) for rel in task.extra_pythonpath_rel]
        extra_env = {
            "PYTHONPATH": os.pathsep.join(pp_entries),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        yield SandboxHandle(workdir=workdir, repo_path=task.repo_path, extra_env=extra_env)
    finally:
        if created_worktree and task.repo_path is not None:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(workdir)],
                cwd=str(task.repo_path.resolve()),
                capture_output=True,
                text=True,
                check=False,
            )
            subprocess.run(
                ["git", "worktree", "prune"],
                cwd=str(task.repo_path.resolve()),
                capture_output=True,
                text=True,
                check=False,
            )
        shutil.rmtree(base_tmp, ignore_errors=True)
