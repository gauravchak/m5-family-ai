"""Upgraded v1 tools: ripgrep search_code, AST outline_file, and HarnessMM post-edit syntax guard."""

from __future__ import annotations

import ast
import os
import pathlib
import py_compile
import re
import shutil
import subprocess
from typing import Any

from harness_lab.tools import WorkspaceTools

TOOL_SCHEMAS_V1: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in a directory relative to the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (default '.')"},
                    "max_entries": {"type": "integer", "description": "Max entries (default 80)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Fast regex search across workspace files (uses ripgrep). Returns file:line:text matches.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or literal pattern to search for"},
                    "path": {"type": "string", "description": "Optional relative file or directory (default '.')"},
                    "max_matches": {"type": "integer", "description": "Max matching lines (default 60)"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "outline_file",
            "description": "Return a compact AST outline (classes, methods, function signatures, and exact line ranges) of a Python file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to a .py file"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the workspace with optional 1-based line range (default 1..400).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to file"},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default 400)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring in an existing file. Automatically runs Python syntax verification on .py files.",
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
            "description": "Create or overwrite a file in the workspace. Automatically runs Python syntax verification on .py files.",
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
            "description": "Run a shell command inside the repository root (python and pytest are already on PATH; do NOT cd to /home/user).",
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


class WorkspaceToolsV1(WorkspaceTools):
    """Extends WorkspaceTools with search_code, AST outline_file, and EDG syntax guards."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("max_output_chars", 10000)
        super().__init__(*args, **kwargs)
        self.edits_made: int = 0
        self.edited_files: list[str] = []
        self.verified_after_last_edit: bool = False
        self.last_shell_exit_code: int | None = None

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        try:
            if name == "search_code":
                return self._search_code(
                    arguments["pattern"],
                    arguments.get("path", "."),
                    int(arguments.get("max_matches", 60)),
                )
            if name == "outline_file":
                return self._outline_file(arguments["path"])
            if name == "read_file":
                return self._read_file(
                    arguments["path"],
                    int(arguments.get("start_line", 1)),
                    int(arguments.get("end_line", 400)),
                )
            if name == "edit_file":
                res = self._edit_file(arguments["path"], arguments["old_text"], arguments["new_text"])
                if res.startswith("OK:"):
                    self.edits_made += 1
                    self.edited_files.append(arguments["path"])
                    self.verified_after_last_edit = False
                    res += self._edg_syntax_guard(arguments["path"])
                return res
            if name == "write_file":
                res = self._write_file(arguments["path"], arguments["content"])
                if res.startswith("OK:"):
                    self.edits_made += 1
                    self.edited_files.append(arguments["path"])
                    self.verified_after_last_edit = False
                    res += self._edg_syntax_guard(arguments["path"])
                return res
            if name == "run_shell":
                out = self._run_shell(arguments["command"], min(int(arguments.get("timeout_s", 60)), 120))
                m = re.match(r"exit_code=(-?\d+)", out)
                rc = int(m.group(1)) if m else -1
                self.last_shell_exit_code = rc
                if self.edits_made > 0 and rc == 0:
                    self.verified_after_last_edit = True
                return out
            return super().execute(name, arguments)
        except Exception as exc:
            return f"ERROR ({type(exc).__name__}): {exc}"

    def _edg_syntax_guard(self, rel_path: str) -> str:
        """HarnessMM EDG deterministic transition: compile-check edited .py files immediately."""
        if not rel_path.endswith(".py"):
            return ""
        target = self._safe_path(rel_path)
        try:
            py_compile.compile(str(target), doraise=True)
            return "\n[EDG syntax_check: OK]"
        except py_compile.PyCompileError as exc:
            return f"\n[EDG syntax_check: FAILED] {exc}"

    def _search_code(self, pattern: str, rel_path: str, max_matches: int) -> str:
        target = self._safe_path(rel_path)
        if not target.exists():
            return f"ERROR: Path not found: {rel_path}"
        rg = shutil.which("rg")
        if rg:
            proc = subprocess.run(
                [rg, "-n", "--no-heading", "--max-count", "20", "-g", "!.git", "-g", "!.venv", pattern, str(target)],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=15,
            )
            lines = proc.stdout.splitlines()
        else:
            regex = re.compile(pattern)
            lines = []
            files = [target] if target.is_file() else sorted(target.rglob("*.py"))
            for fp in files:
                if ".git" in fp.parts or ".venv" in fp.parts or "__pycache__" in fp.parts:
                    continue
                try:
                    for idx, line in enumerate(fp.read_text(errors="replace").splitlines(), 1):
                        if regex.search(line):
                            rel = fp.relative_to(self.root)
                            lines.append(f"{rel}:{idx}:{line}")
                            if len(lines) >= max_matches:
                                break
                except OSError:
                    continue
                if len(lines) >= max_matches:
                    break
        if not lines:
            return f"No matches for pattern {pattern!r} under {rel_path}."
        if len(lines) > max_matches:
            lines = lines[:max_matches] + [f"... ({len(lines) - max_matches} more matches truncated)"]
        return "\n".join(lines)[: self.max_output_chars]

    def _outline_file(self, rel_path: str) -> str:
        target = self._safe_path(rel_path)
        if not target.is_file():
            return f"ERROR: File not found: {rel_path}"
        src = target.read_text(errors="replace")
        total = len(src.splitlines())
        try:
            tree = ast.parse(src)
        except SyntaxError as exc:
            return f"ERROR: SyntaxError parsing {rel_path}: {exc}"
        out = [f"# AST Outline: {rel_path} ({total} lines)"]
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [a.arg for a in node.args.args]
                kw = [a.arg for a in node.args.kwonlyargs]
                sig = ", ".join(args + (["*"] + kw if kw else []))
                out.append(f"def {node.name}({sig})  [L{node.lineno}-L{node.end_lineno}]")
            elif isinstance(node, ast.ClassDef):
                out.append(f"class {node.name}  [L{node.lineno}-L{node.end_lineno}]")
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        args = [a.arg for a in item.args.args]
                        kw = [a.arg for a in item.args.kwonlyargs]
                        sig = ", ".join(args + (["*"] + kw if kw else []))
                        out.append(f"  def {item.name}({sig})  [L{item.lineno}-L{item.end_lineno}]")
        return "\n".join(out)[: self.max_output_chars]
