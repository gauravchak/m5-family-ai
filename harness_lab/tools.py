"""Sandboxed filesystem and shell tools exposed to local coding/ML agents."""

from __future__ import annotations

import os
import pathlib
import subprocess
from typing import Any


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in a directory relative to the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (default '.')"},
                    "max_entries": {"type": "integer", "description": "Max entries to return (default 80)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the workspace with optional 1-based line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to file"},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default 250)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring in an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to file"},
                    "old_text": {"type": "string", "description": "Exact existing text to replace"},
                    "new_text": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to file"},
                    "content": {"type": "string", "description": "Full file contents"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command inside the workspace (for running python, pytest, unittest, grep, etc.).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run"},
                    "timeout_s": {"type": "integer", "description": "Timeout in seconds (default 60, max 120)"},
                },
                "required": ["command"],
            },
        },
    },
]


class WorkspaceTools:
    """Executes tool calls strictly confined inside ``workspace_root``."""

    def __init__(
        self,
        workspace_root: pathlib.Path,
        *,
        python_bin: str | None = None,
        extra_env: dict[str, str] | None = None,
        max_output_chars: int = 8000,
    ) -> None:
        self.root = workspace_root.resolve()
        self.python_bin = python_bin
        self.extra_env = extra_env or {}
        self.max_output_chars = max_output_chars

    def _safe_path(self, rel_path: str) -> pathlib.Path:
        candidate = (self.root / rel_path).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise ValueError(f"Path escapes workspace: {rel_path}")
        return candidate

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        try:
            if name == "list_files":
                return self._list_files(arguments.get("path", "."), int(arguments.get("max_entries", 80)))
            if name == "read_file":
                return self._read_file(
                    arguments["path"],
                    int(arguments.get("start_line", 1)),
                    int(arguments.get("end_line", 250)),
                )
            if name == "edit_file":
                return self._edit_file(arguments["path"], arguments["old_text"], arguments["new_text"])
            if name == "write_file":
                return self._write_file(arguments["path"], arguments["content"])
            if name == "run_shell":
                return self._run_shell(arguments["command"], min(int(arguments.get("timeout_s", 60)), 120))
            return f"ERROR: Unknown tool '{name}'"
        except Exception as exc:
            return f"ERROR ({type(exc).__name__}): {exc}"

    def _list_files(self, rel_path: str, max_entries: int) -> str:
        target = self._safe_path(rel_path)
        if not target.exists():
            return f"ERROR: Directory not found: {rel_path}"
        entries = []
        for item in sorted(target.iterdir()):
            if item.name in {".git", "__pycache__", ".venv", ".pytest_cache"}:
                continue
            suffix = "/" if item.is_dir() else ""
            entries.append(f"{item.name}{suffix}")
            if len(entries) >= max_entries:
                entries.append("... (truncated)")
                break
        return "\n".join(entries) if entries else "(empty directory)"

    def _read_file(self, rel_path: str, start_line: int, end_line: int) -> str:
        target = self._safe_path(rel_path)
        if not target.is_file():
            return f"ERROR: File not found: {rel_path}"
        lines = target.read_text(errors="replace").splitlines()
        total = len(lines)
        start = max(1, start_line)
        end = min(total, max(start, end_line))
        numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
        header = f"# {rel_path} (lines {start}-{end} of {total})\n"
        out = header + "\n".join(numbered)
        return out[: self.max_output_chars]

    def _edit_file(self, rel_path: str, old_text: str, new_text: str) -> str:
        target = self._safe_path(rel_path)
        if not target.is_file():
            return f"ERROR: File not found: {rel_path}"
        content = target.read_text()
        count = content.count(old_text)
        if count == 0:
            return f"ERROR: old_text not found in {rel_path}. Read the file to check exact text."
        if count > 1:
            return f"ERROR: old_text matched {count} times in {rel_path}; provide more surrounding context."
        target.write_text(content.replace(old_text, new_text, 1))
        return f"OK: Edited {rel_path} (replaced 1 occurrence)."

    def _write_file(self, rel_path: str, content: str) -> str:
        target = self._safe_path(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        return f"OK: Wrote {rel_path} ({len(content)} bytes)."

    def _run_shell(self, command: str, timeout_s: int) -> str:
        env = os.environ.copy()
        env.update(self.extra_env)
        if self.python_bin:
            bin_dir = str(pathlib.Path(self.python_bin).parent)
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["PYTHON"] = self.python_bin
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(self.root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return f"ERROR: Command timed out after {timeout_s}s"
        combined = f"exit_code={proc.returncode}\n"
        if proc.stdout:
            combined += f"--- stdout ---\n{proc.stdout}"
        if proc.stderr:
            combined += f"\n--- stderr ---\n{proc.stderr}"
        if len(combined) > self.max_output_chars:
            half = self.max_output_chars // 2
            combined = combined[:half] + "\n... [truncated] ...\n" + combined[-half:]
        return combined
