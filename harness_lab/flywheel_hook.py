"""Passive Antigravity Lifecycle Hook for the Harness RSI Flywheel.

Triggered on `PostToolUse` (`run_command|edit_file|write_file`) and `Stop`.
Reads camelCase protojson hook input from stdin, logs sanitized engineering
telemetry into `$HARNESS_FLYWHEEL_DIR/sessions.jsonl`, and
emits strict valid protojson output (`{}` or `{"decision": "allow"}`).

Design guarantees:
  - Strictly fail-open (never raises, never blocks any tool or agent stop).
  - Ultra-fast (<20ms; no network calls, minimal filesystem work).
  - Secret-safe (redacts Bearer tokens, API keys, and HF tokens before logging).
"""

from __future__ import annotations

import fcntl
import json
import os
import pathlib
import re
import sys
from datetime import datetime, timezone
from typing import Any

FLYWHEEL_FILE = pathlib.Path(os.environ.get("HARNESS_FLYWHEEL_DIR", str(pathlib.Path(__file__).resolve().parent.parent / "flywheel"))) / "sessions.jsonl"
CODE_ROOT = pathlib.Path(os.environ.get("HARNESS_REPO_ROOT", str(pathlib.Path.home() / "code"))).resolve()

_SECRET_RE = re.compile(
    r"(Bearer\s+[A-Za-z0-9._\-]+|"
    r"(?:HF_TOKEN|API_KEY|OMLX_API_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY|TOKEN|SECRET|PASSWORD)\s*[=:]\s*['\"]?[^\s'\";]+)",
    re.IGNORECASE,
)


def _redact(text: str, max_len: int = 300) -> str:
    cleaned = _SECRET_RE.sub("[REDACTED]", text or "")
    return cleaned[:max_len]


def _detect_repo(path_hint: str) -> str:
    if not path_hint:
        return ""
    try:
        p = pathlib.Path(path_hint).expanduser().resolve()
        rel = p.relative_to(CODE_ROOT)
        return rel.parts[0] if rel.parts else ""
    except Exception:
        return ""


def _build_record(payload: dict[str, Any]) -> dict[str, Any]:
    event = str(payload.get("hookEventName") or "")
    cwd = str(payload.get("cwd") or "")
    rec: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "conversation_id": str(payload.get("conversationId") or ""),
        "step_idx": payload.get("stepIdx"),
        "cwd": cwd,
        "repo": _detect_repo(cwd),
    }

    if event == "PostToolUse":
        tc = payload.get("toolCall") or {}
        tname = str(tc.get("name") or "")
        args = tc.get("args") or {}
        rec["tool_name"] = tname
        rec["had_error"] = bool(payload.get("error"))
        if payload.get("error"):
            rec["error"] = _redact(str(payload.get("error")), 200)

        if tname == "run_command":
            cmd = str(args.get("CommandLine") or "")
            rec["command"] = _redact(cmd, 240)
            rec["is_test_cmd"] = any(
                k in cmd for k in ("pytest", "unittest", "dry-check", "py_compile")
            )
        elif tname in ("edit_file", "write_file"):
            target_path = str(args.get("Path") or "")
            rec["file_path"] = target_path
            if not rec["repo"]:
                rec["repo"] = _detect_repo(target_path)
    elif event == "Stop":
        rec["termination_reason"] = str(payload.get("terminationReason") or "")
        rec["fully_idle"] = bool(payload.get("fullyIdle", True))
        rec["last_user_input"] = _redact(str(payload.get("lastUserInput") or ""), 200)

    return rec


def main() -> None:
    event = ""
    try:
        raw = sys.stdin.read().strip()
        if raw:
            payload = json.loads(raw)
            event = str(payload.get("hookEventName") or "")
            rec = _build_record(payload)
            FLYWHEEL_FILE.parent.mkdir(parents=True, exist_ok=True)
            with FLYWHEEL_FILE.open("a", encoding="utf-8") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    f.write(json.dumps(rec) + "\n")
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except Exception:
        # Strictly fail-open: never disrupt Antigravity tool execution
        pass

    if event == "Stop":
        sys.stdout.write('{"decision":"allow"}\n')
    else:
        sys.stdout.write("{}\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
