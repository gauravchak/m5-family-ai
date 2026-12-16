"""Dual-transport MCP Server (`local-harness`) for Antigravity & Home LAN clients.

Exposes the M5 Pro Mac mini's verified local LLM harness (`qwen4-35b-a3b-oq4e` x
`harness_v1`, plus Best-of-3 Test-Time Compute) over:
  1. Stdio transport (`--transport stdio`) — spawned directly by Antigravity on M5 Pro.
  2. Streamable HTTP transport (`--transport streamable-http --host 0.0.0.0 --port $M5_HARNESS_MCP_PORT`)
     — always-on LaunchAgent on home Wi-Fi (`http://<YOUR_MAC_HOST>.local:<PORT>/mcp`) protected by
     Bearer auth using `~/.omlx/api_key`.

All delegated coding/ML edits run strictly inside disposable `git worktree` sandboxes
and log traces/diffs into `$HARNESS_FLYWHEEL_DIR` (`./flywheel/`) for the RSI loop.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hmac
import json
import os
import pathlib
import shlex
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

from harness_lab import harness_v1
from harness_lab.client import LocalLLMClient
from harness_lab.market_tools import MARKET_TOOL_SCHEMAS, execute_market_tool
from harness_lab.sandbox import TaskSpec, open_sandbox
from harness_lab.tools import WorkspaceTools

def _default_omlx_url() -> str:
    url = os.environ.get("OMLX_BASE_URL", "").strip()
    if url:
        return url.rstrip("/")
    port = os.environ.get("M5_OMLX_PORT", "").strip()
    return f"http://127.0.0.1:{port}/v1" if port else ""


def _default_brain_url() -> str:
    url = os.environ.get("PERSONAL_BRAIN_URL", "").strip()
    if url:
        return url.rstrip("/")
    port = os.environ.get("M5_PERSONAL_BRAIN_PORT", "").strip()
    return f"http://127.0.0.1:{port}" if port else ""


DEFAULT_MODEL = "qwen4-35b-a3b-oq4e"
DEFAULT_PRESERVE_REASONING = (
    os.environ.get("HARNESS_PRESERVE_REASONING", "1").strip().lower()
    not in ("0", "false", "no")
)
DEFAULT_OMLX_URL = _default_omlx_url()
DEFAULT_BRAIN_URL = _default_brain_url()
DEFAULT_BRAIN_USER = os.environ.get("PERSONAL_BRAIN_USER", "default")
DEFAULT_API_KEY_PATH = pathlib.Path.home() / ".omlx" / "api_key"
DEFAULT_PY313_BASE = os.environ.get("HARNESS_PYTHON", sys.executable)
ALLOWED_REPO_ROOT = pathlib.Path(os.environ.get("HARNESS_REPO_ROOT", str(pathlib.Path.home() / "code"))).resolve()
FLYWHEEL_DIR = pathlib.Path(os.environ.get("HARNESS_FLYWHEEL_DIR", str(pathlib.Path(__file__).resolve().parent.parent / "flywheel")))

mcp = MCPServer(
    name="local-harness",
    instructions=(
        "Local Apple M5 Pro coding & ML harness server powered by Qwen4-35B-A3B-oQ4e "
        "on Splash 1.8.0 (1M context, 158 tok/s) with automatic Personal-Brain "
        "context injection and live Market Data (yfinance + FRED) auto-tool-calling. "
        "Use `local_solve_subtask` to delegate scoped coding/ML tasks into disposable "
        "git worktree sandboxes (fast pass@1 or best_of_3), `local_review_diff` for "
        "ML/bug-trap audits, `local_quick_ask` for zero-cost local reasoning and live "
        "market/macro queries (automatically calls yfinance/FRED when needed), and "
        "`local_stack_status` for health/flywheel stats."
    ),
)


def _read_api_key() -> str:
    env_key = os.environ.get("OMLX_API_KEY") or os.environ.get("HARNESS_MCP_API_KEY")
    if env_key:
        return env_key.strip()
    if DEFAULT_API_KEY_PATH.exists():
        return DEFAULT_API_KEY_PATH.read_text().strip()
    return ""


def _brain_request(
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout_s: float = 2.5,
) -> dict[str, Any] | None:
    """Best-effort HTTP JSON call to Personal-Brain; returns None on failure."""
    if not DEFAULT_BRAIN_URL:
        return None
    key = _read_api_key()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(f"{DEFAULT_BRAIN_URL}{path}", data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read())
    except Exception:
        return None


def _fetch_brain_context(
    query: str,
    *,
    user_id: str = DEFAULT_BRAIN_USER,
    persona: str = "coder",
    limit: int = 6,
) -> str:
    data = _brain_request(
        "/api/v1/context",
        {
            "user_id": user_id,
            "user_name": user_id,
            "query": query[:1200],
            "persona": persona,
            "limit": limit,
        },
        timeout_s=2.5,
    )
    if not isinstance(data, dict):
        return ""
    return str(data.get("context_block") or "").strip()


def _post_brain_turn_async(
    content: str,
    *,
    user_id: str = DEFAULT_BRAIN_USER,
    source: str = "local_harness",
    persona: str = "coder",
) -> None:
    if not content.strip():
        return
    threading.Thread(
        target=_brain_request,
        args=("/api/v1/turn",),
        kwargs={
            "payload": {
                "user_id": user_id,
                "content": content[:4000],
                "source": source,
                "persona": persona,
                "extract_now": False,
            },
            "timeout_s": 3.0,
        },
        daemon=True,
    ).start()


def _resolve_repo_path(repo_path: str) -> pathlib.Path:
    p = pathlib.Path(repo_path).expanduser().resolve()
    try:
        p.relative_to(ALLOWED_REPO_ROOT)
    except ValueError as exc:
        raise ValueError(
            f"repo_path {str(p)!r} must be inside {str(ALLOWED_REPO_ROOT)!r}"
        ) from exc
    if not p.is_dir() or not (p / ".git").exists():
        raise ValueError(f"repo_path {str(p)!r} is not a git repository")
    return p


def _detect_python_and_pypath(repo: pathlib.Path) -> tuple[str, tuple[str, ...]]:
    venv_py = repo / ".venv" / "bin" / "python"
    py_bin = str(venv_py) if venv_py.is_file() else DEFAULT_PY313_BASE
    extra: list[str] = []
    if (repo / "src").is_dir():
        extra.append("src")
    extra.append(".")
    return py_bin, tuple(extra)


_SHELL_META = (";", "&&", "||", "|", "`", "$(", ">", "<", "\n", "\r")
_ALLOWED_VERIFY_BINS = {"pytest", "python", "python3", "ruff", "uv"}


def _parse_verify_cmd(verify_cmd: str) -> list[str]:
    """Validate and split `verify_cmd` without `shell=True` unless explicitly opted in."""
    if os.environ.get("HARNESS_ALLOW_UNSAFE_VERIFY") == "1":
        return []
    for tok in _SHELL_META:
        if tok in verify_cmd:
            raise ValueError(f"Unsafe shell operator {tok!r} in verify_cmd")
    parts = shlex.split(verify_cmd)
    if not parts:
        return []
    if "/" in parts[0] or "\\" in parts[0]:
        raise ValueError(f"verify_cmd must use a bare executable name, not a path: {parts[0]!r}")
    exe_name = parts[0]
    if exe_name not in _ALLOWED_VERIFY_BINS:
        raise ValueError(
            f"verify_cmd executable {exe_name!r} not in allowlist {sorted(_ALLOWED_VERIFY_BINS)} "
            "(set HARNESS_ALLOW_UNSAFE_VERIFY=1 to override)"
        )
    if exe_name in ("python", "python3") and any(a == "-c" or a.startswith("-c") for a in parts[1:]):
        raise ValueError("Inline 'python -c' is disallowed in verify_cmd (set HARNESS_ALLOW_UNSAFE_VERIFY=1 to override)")
    return parts


def _run_verify_cmd(
    workdir: pathlib.Path,
    verify_cmd: str,
    python_bin: str,
    extra_env: dict[str, str],
    timeout_s: int = 120,
) -> tuple[bool, str]:
    env = os.environ.copy()
    env.update(extra_env)
    py_dir = str(pathlib.Path(python_bin).parent)
    env["PATH"] = f"{py_dir}:{env.get('PATH', '')}"
    parts = _parse_verify_cmd(verify_cmd)
    if parts:
        proc = subprocess.run(
            parts,
            cwd=str(workdir),
            env=env,
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    else:
        proc = subprocess.run(
            verify_cmd,
            cwd=str(workdir),
            env=env,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode == 0, out.strip()


def _execute_one_attempt(
    *,
    repo: pathlib.Path,
    task_prompt: str,
    verify_cmd: str,
    model: str,
    max_turns: int,
    temperature: float,
    attempt_idx: int,
    run_dir: pathlib.Path,
    preserve_reasoning: bool = DEFAULT_PRESERVE_REASONING,
) -> dict[str, Any]:
    py_bin, extra_pypath = _detect_python_and_pypath(repo)
    spec = TaskSpec(
        task_id=f"mcp_{repo.name}_a{attempt_idx}",
        tier="flywheel",
        split="dev",
        category="mcp_delegated",
        title=f"MCP delegated subtask in {repo.name}",
        prompt=task_prompt,
        repo_path=repo,
        python_bin=py_bin,
        extra_pythonpath_rel=extra_pypath,
    )
    client = LocalLLMClient(base_url=DEFAULT_OMLX_URL, model=model)
    with open_sandbox(spec) as sb:
        tools = WorkspaceTools(sb.workdir, python_bin=py_bin, extra_env=sb.extra_env)
        agent_res = harness_v1.run_agent(
            task_prompt,
            tools,
            client,
            max_turns=max_turns,
            temperature=temperature,
            preserve_reasoning=preserve_reasoning,
        )
        t_v = time.perf_counter()
        if verify_cmd.strip():
            passed, verify_log = _run_verify_cmd(
                sb.workdir, verify_cmd, py_bin, sb.extra_env
            )
        else:
            passed, verify_log = True, "(no verify_cmd provided)"
        verify_s = round(time.perf_counter() - t_v, 3)
        patch_diff = sb.git_diff()

    kv_pct = round(
        100.0 * agent_res.cached_tokens / max(agent_res.prompt_tokens, 1), 1
    )
    adir = run_dir / f"attempt_{attempt_idx}"
    adir.mkdir(parents=True, exist_ok=True)
    record = {
        "attempt": attempt_idx,
        "temperature": temperature,
        "passed": bool(passed),
        "model": model,
        "harness_version": f"{harness_v1.HARNESS_VERSION}+hu1" if preserve_reasoning else harness_v1.HARNESS_VERSION,
        "preserve_reasoning": bool(preserve_reasoning),
        "turns": agent_res.turns,
        "tool_calls_count": agent_res.tool_calls_count,
        "prompt_tokens": agent_res.prompt_tokens,
        "completion_tokens": agent_res.completion_tokens,
        "cached_tokens": agent_res.cached_tokens,
        "kv_cache_hit_pct": kv_pct,
        "wall_time_s": agent_res.wall_time_s,
        "verify_time_s": verify_s,
        "stop_reason": agent_res.stop_reason,
    }
    (adir / "result.json").write_text(json.dumps(record, indent=2))
    (adir / "patch.diff").write_text(patch_diff)
    (adir / "verify.log").write_text(verify_log)
    with (adir / "trace.jsonl").open("w") as f:
        for ev in agent_res.trace:
            f.write(json.dumps(ev) + "\n")

    return {
        **record,
        "verify_output_tail": "\n".join(verify_log.splitlines()[-25:]),
        "patch_diff": patch_diff,
        "final_message": agent_res.final_message[:1500],
    }


@mcp.tool()
def local_solve_subtask(
    repo_path: str,
    task_prompt: str,
    verify_cmd: str = "",
    mode: str = "auto",
    model: str = DEFAULT_MODEL,
    max_turns: int = 28,
    use_brain: bool = True,
    preserve_reasoning: bool = DEFAULT_PRESERVE_REASONING,
) -> dict[str, Any]:
    """Delegate a coding or ML subtask to the local M5 Pro harness in an isolated git worktree.

    Never modifies the main working tree: runs inside a disposable git worktree sandbox,
    verifies with `verify_cmd`, logs the trace to `$HARNESS_FLYWHEEL_DIR/mcp_runs/`, and
    returns the verified `patch_diff` for review.

    Args:
        repo_path: Absolute path to a git repo under `$HARNESS_REPO_ROOT` (e.g. `~/code/your-repo`).
        task_prompt: Clear specification of the change/fix to implement and verify.
        verify_cmd: Shell verification command run inside the sandbox (e.g. `pytest tests/losses/test_combined.py -q`).
        mode: `"auto"` (greedy attempt 0 first; only escalates to 2 parallel temp=0.35 samples if verification fails), `"fast"` (single greedy attempt), or `"best_of_3"` (always 3 attempts).
        model: Local oMLX model ID (default: `"qwen4-35b-a3b-oq4e"`).
        max_turns: Maximum tool-calling turns per attempt (default: 28).
        use_brain: Inject Personal-Brain (`persona="coder"`) context and log run outcome asynchronously.
        preserve_reasoning: Preserve assistant `reasoning_content` across tool-call turns (`H-U1`, default: True).
    """
    repo = _resolve_repo_path(repo_path)
    if mode not in ("auto", "fast", "best_of_3"):
        raise ValueError("mode must be 'auto', 'fast', or 'best_of_3'")
    if verify_cmd.strip():
        _parse_verify_cmd(verify_cmd)

    brain_ctx = (
        _fetch_brain_context(f"{repo.name} {task_prompt[:600]}", persona="coder", limit=6)
        if use_brain
        else ""
    )
    effective_prompt = f"{brain_ctx}\n\n### Task\n{task_prompt}" if brain_ctx else task_prompt

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_id = f"{ts}_{uuid.uuid4().hex[:6]}_{repo.name}_{mode}"
    (FLYWHEEL_DIR / "mcp_runs").mkdir(parents=True, exist_ok=True)
    run_dir = FLYWHEEL_DIR / "mcp_runs" / run_id
    run_dir.mkdir(parents=False, exist_ok=False)
    for d in (FLYWHEEL_DIR, FLYWHEEL_DIR / "mcp_runs", run_dir):
        try:
            os.chmod(d, 0o700)
        except Exception:
            pass
    (run_dir / "request.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "repo_path": str(repo),
                "task_prompt": task_prompt,
                "verify_cmd": verify_cmd,
                "mode": mode,
                "model": model,
                "max_turns": max_turns,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
    )

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    escalated = False

    if mode in ("fast", "auto"):
        a0 = _execute_one_attempt(
            repo=repo,
            task_prompt=effective_prompt,
            verify_cmd=verify_cmd,
            model=model,
            max_turns=max_turns,
            temperature=0.0,
            attempt_idx=0,
            run_dir=run_dir,
            preserve_reasoning=preserve_reasoning,
        )
        results.append(a0)
        if mode == "auto" and not a0["passed"]:
            escalated = True
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futs = [
                    pool.submit(
                        _execute_one_attempt,
                        repo=repo,
                        task_prompt=effective_prompt,
                        verify_cmd=verify_cmd,
                        model=model,
                        max_turns=max_turns,
                        temperature=0.35,
                        attempt_idx=i,
                        run_dir=run_dir,
                        preserve_reasoning=preserve_reasoning,
                    )
                    for i in (1, 2)
                ]
                for fut in concurrent.futures.as_completed(futs):
                    results.append(fut.result())
    else:
        temps = [0.0, 0.35, 0.35]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs = [
                pool.submit(
                    _execute_one_attempt,
                    repo=repo,
                    task_prompt=effective_prompt,
                    verify_cmd=verify_cmd,
                    model=model,
                    max_turns=max_turns,
                    temperature=t,
                    attempt_idx=i,
                    run_dir=run_dir,
                    preserve_reasoning=preserve_reasoning,
                )
                for i, t in enumerate(temps)
            ]
            for fut in concurrent.futures.as_completed(futs):
                results.append(fut.result())

    results.sort(key=lambda r: r["attempt"])
    passing = [r for r in results if r["passed"]]
    winner = (
        min(passing, key=lambda r: r["wall_time_s"])
        if passing
        else max(results, key=lambda r: len(r["patch_diff"]))
    )
    total_wall = round(time.perf_counter() - t0, 2)

    summary = {
        "run_id": run_id,
        "mode": mode,
        "escalated": escalated,
        "passed": bool(passing),
        "attempts_run": len(results),
        "attempts_passed": len(passing),
        "winning_attempt": winner["attempt"],
        "model": model,
        "harness_version": harness_v1.HARNESS_VERSION,
        "total_wall_s": total_wall,
        "winner_wall_s": winner["wall_time_s"],
        "winner_turns": winner["turns"],
        "winner_kv_cache_hit_pct": winner["kv_cache_hit_pct"],
        "brain_context_used": bool(brain_ctx),
        "trace_dir": str(run_dir),
        "verify_output_tail": winner["verify_output_tail"],
        "patch_diff": winner["patch_diff"],
        "final_message": winner["final_message"],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if use_brain:
        _post_brain_turn_async(
            f"local_solve_subtask {run_id} ({repo.name}): passed={summary['passed']} "
            f"model={model} harness={harness_v1.HARNESS_VERSION} wall={total_wall}s "
            f"task={task_prompt[:300]}",
            source="local_solve_subtask",
            persona="coder",
        )
    return summary


@mcp.tool()
def local_review_diff(
    repo_path: str,
    diff_text: str = "",
    file_paths: str = "",
    focus: str = "ml_bugs",
    model: str = DEFAULT_MODEL,
    use_brain: bool = True,
) -> dict[str, Any]:
    """Run a zero-cost local code/ML bug-trap review on a git diff or selected files.

    Args:
        repo_path: Absolute path to a git repo under `$HARNESS_REPO_ROOT`.
        diff_text: Optional unified diff text. If empty and `file_paths` is empty, uses `git diff` of `repo_path`.
        file_paths: Optional comma-separated relative file paths inside `repo_path` to inspect.
        focus: `"ml_bugs"` (checks broadcast axes, causal masking, padding sentinels, gradients, tie handling) or `"general"`.
        model: Local oMLX model ID (default: `"qwen4-35b-a3b-oq4e"`; use `"qwen3.8-27b-oq4e"` for dense verification).
    """
    repo = _resolve_repo_path(repo_path)
    payload_parts: list[str] = []
    if diff_text.strip():
        payload_parts.append("### Provided Diff\n```diff\n" + diff_text[:30000] + "\n```")
    elif file_paths.strip():
        for rel in [s.strip() for s in file_paths.split(",") if s.strip()]:
            fp = (repo / rel).resolve()
            fp.relative_to(repo)
            if fp.is_file():
                payload_parts.append(
                    f"### File: {rel}\n```python\n{fp.read_text()[:15000]}\n```"
                )
    else:
        proc = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=15,
        )
        raw_diff = (proc.stdout or "").strip()
        untracked_proc = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=15,
        )
        untracked_sections: list[str] = []
        for rel in [ln.strip() for ln in (untracked_proc.stdout or "").splitlines() if ln.strip()][:10]:
            fp = (repo / rel).resolve()
            try:
                fp.relative_to(repo)
            except ValueError:
                continue
            if fp.is_file() and fp.stat().st_size <= 64_000:
                try:
                    untracked_sections.append(f"### New Untracked File: {rel}\n```\n{fp.read_text(errors='replace')[:8000]}\n```")
                except Exception:
                    pass
        if not raw_diff and not untracked_sections:
            return {
                "model": model,
                "review": "No uncommitted git diff or untracked files found in repository.",
                "latency_s": 0.0,
            }
        if raw_diff:
            payload_parts.append("### Working Tree Diff\n```diff\n" + raw_diff[:30000] + "\n```")
        if untracked_sections:
            payload_parts.extend(untracked_sections)

    checklist = (
        "Focus intensely on silent ML/PyTorch & algorithmic bug traps:\n"
        "1. Tensor broadcasting axes (e.g., unsqueeze(0) vs unsqueeze(1)) & shape mismatches\n"
        "2. Causal / future-token leakage or off-diagonal masks accidentally masking positives\n"
        "3. Negative padding sentinels (e.g., PAD_ITEM = -1) entering nn.Embedding or gather\n"
        "4. Non-leaf .grad, detached gradients, numerical instability (log(0), exp overflow)\n"
        "5. Tie handling, off-by-one indexing, and determinism/invariance bugs."
        if focus == "ml_bugs"
        else "Focus on correctness, edge cases, API regressions, concurrency, and test coverage."
    )
    brain_ctx = (
        _fetch_brain_context(f"{repo.name} {focus} {file_paths}", persona="coder", limit=6)
        if use_brain
        else ""
    )
    sys_review = (
        "You are a ruthless senior ML & Python code reviewer. Be concise and concrete: "
        "cite exact file/line/symbol for each real bug or risk, ranked Critical / High / Medium, "
        "or state 'NO BUGS FOUND' if clean.\n\n" + checklist
    )
    if brain_ctx:
        sys_review += "\n\n" + brain_ctx

    client = LocalLLMClient(base_url=DEFAULT_OMLX_URL, model=model)
    resp = client.chat(
        [
            {"role": "system", "content": sys_review},
            {"role": "user", "content": "\n\n".join(payload_parts)},
        ],
        temperature=0.0,
        max_tokens=2048,
        extra_body={"thinking_budget": 1024},
    )

    FLYWHEEL_DIR.mkdir(parents=True, exist_ok=True)
    with (FLYWHEEL_DIR / "reviews.jsonl").open("a") as f:
        f.write(
            json.dumps(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "repo": repo.name,
                    "focus": focus,
                    "model": model,
                    "latency_s": resp.latency_s,
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "cached_tokens": resp.cached_tokens,
                }
            )
            + "\n"
        )

    if use_brain and "NO BUGS FOUND" not in (resp.content or "").upper():
        _post_brain_turn_async(
            f"local_review_diff ({repo.name}, focus={focus}): {resp.content[:900]}",
            source="local_review_diff",
            persona="coder",
        )

    return {
        "model": model,
        "focus": focus,
        "latency_s": resp.latency_s,
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "cached_tokens": resp.cached_tokens,
        "brain_context_used": bool(brain_ctx),
        "review": resp.content,
    }


@mcp.tool()
def local_quick_ask(
    prompt: str,
    system_prompt: str = "You are a concise, technically rigorous software and ML assistant.",
    model: str = DEFAULT_MODEL,
    max_tokens: int = 2048,
    thinking_budget: int = 1024,
    persona: str = "auto",
    use_brain: bool = True,
    enable_tools: bool = True,
    max_tool_turns: int = 4,
) -> dict[str, Any]:
    """Fast zero-cost local completion on your M5 Pro (`qwen4-35b-a3b-oq4e` or `qwen3.6-35b-a3b-4bit`).

    When `enable_tools=True` (default), exposes live Market Data tools (`get_market_snapshot`,
    `get_ticker_quote`, `get_fred_macro` via yfinance + FRED) with `tool_choice="auto"` so the
    local model automatically decides when to fetch live quotes, indices, or macro indicators.
    """
    brain_ctx = _fetch_brain_context(prompt, persona=persona, limit=6) if use_brain else ""
    sys_parts = [system_prompt]
    if enable_tools:
        today_str = datetime.now().strftime("%Y-%m-%d (%A)")
        sys_parts.append(
            f"Today's local date is {today_str}. "
            "You have live Market Data tools (`get_market_snapshot`, `get_ticker_quote`, "
            "`get_fred_macro`) powered by yfinance + FRED. Call them automatically whenever "
            "the user asks about stock markets, tickers, watchlists, indices, yields, oil, "
            "gold, crypto, or macro indicators; do NOT call them for unrelated coding or "
            "general questions."
        )
    if brain_ctx:
        sys_parts.append(brain_ctx)
    effective_sys = "\n\n".join(sys_parts)

    client = LocalLLMClient(base_url=DEFAULT_OMLX_URL, model=model)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": effective_sys},
        {"role": "user", "content": prompt},
    ]
    extra = {"thinking_budget": thinking_budget} if thinking_budget is not None else None
    active_tools = MARKET_TOOL_SCHEMAS if enable_tools else None
    turns_budget = max(1, min(int(max_tool_turns), 8)) if enable_tools else 1

    t0 = time.perf_counter()
    total_prompt = 0
    total_comp = 0
    total_cached = 0
    turns = 0
    tools_called: list[dict[str, Any]] = []
    final_content = ""
    need_final_synthesis = False

    def _run_one_tool(tc: dict[str, Any], turn_idx: int, call_idx: int) -> tuple[dict[str, Any], dict[str, Any]]:
        fn = tc.get("function") or {}
        t_name = str(fn.get("name") or "")
        raw_args = fn.get("arguments", "{}")
        try:
            parsed = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            if not isinstance(parsed, dict):
                parsed = {}
        except json.JSONDecodeError as exc:
            return (
                {"name": t_name, "arguments": {"_raw": raw_args}},
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id") or f"call_{turn_idx}_{call_idx}",
                    "name": t_name,
                    "content": json.dumps({"error": f"Invalid JSON arguments: {exc}"}),
                },
            )
        out = execute_market_tool(t_name, parsed)
        return (
            {"name": t_name, "arguments": parsed},
            {
                "role": "tool",
                "tool_call_id": tc.get("id") or f"call_{turn_idx}_{call_idx}",
                "name": t_name,
                "content": out,
            },
        )

    for turn in range(1, turns_budget + 1):
        turns = turn
        resp = client.chat(
            messages,
            tools=active_tools,
            temperature=0.0,
            max_tokens=max_tokens,
            extra_body=extra,
        )
        total_prompt += resp.prompt_tokens
        total_comp += resp.completion_tokens
        total_cached += resp.cached_tokens

        if not resp.tool_calls:
            final_content = resp.content
            need_final_synthesis = False
            break

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": resp.content or None,
            "tool_calls": resp.tool_calls,
        }
        if DEFAULT_PRESERVE_REASONING and resp.reasoning:
            assistant_msg["reasoning_content"] = resp.reasoning
        messages.append(assistant_msg)
        if len(resp.tool_calls) > 1:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(4, len(resp.tool_calls))
            ) as pool:
                futs = [
                    pool.submit(_run_one_tool, tc, turn, idx)
                    for idx, tc in enumerate(resp.tool_calls)
                ]
                results_pair = [f.result() for f in futs]
        else:
            results_pair = [_run_one_tool(resp.tool_calls[0], turn, 0)]

        for rec, tool_msg in results_pair:
            tools_called.append(rec)
            messages.append(tool_msg)
        need_final_synthesis = True

    if need_final_synthesis:
        turns += 1
        resp = client.chat(
            messages,
            tools=None,
            temperature=0.0,
            max_tokens=max_tokens,
            extra_body=extra,
        )
        total_prompt += resp.prompt_tokens
        total_comp += resp.completion_tokens
        total_cached += resp.cached_tokens
        final_content = resp.content

    return {
        "model": model,
        "latency_s": round(time.perf_counter() - t0, 3),
        "turns": turns,
        "prompt_tokens": total_prompt,
        "completion_tokens": total_comp,
        "cached_tokens": total_cached,
        "brain_context_used": bool(brain_ctx),
        "tools_enabled": enable_tools,
        "tools_called": tools_called,
        "content": final_content,
    }


@mcp.tool()
def local_stack_status() -> dict[str, Any]:
    """Check live oMLX models, active harness version, and flywheel telemetry counts."""
    key = _read_api_key()
    models: list[str] = []
    omlx_ok = False
    omlx_err = ""
    if not DEFAULT_OMLX_URL:
        omlx_err = "OMLX_BASE_URL (or M5_OMLX_PORT) is not configured"
    else:
        try:
            req = urllib.request.Request(
                f"{DEFAULT_OMLX_URL}/models",
                headers={"Authorization": f"Bearer {key}"} if key else {},
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                body = json.loads(r.read())
                models = [m["id"] for m in body.get("data", [])]
                omlx_ok = True
        except Exception as exc:
            omlx_err = str(exc)

    mcp_runs_dir = FLYWHEEL_DIR / "mcp_runs"
    runs_total = 0
    runs_passed = 0
    if mcp_runs_dir.is_dir():
        for sfile in mcp_runs_dir.glob("*/summary.json"):
            try:
                s = json.loads(sfile.read_text())
                runs_total += 1
                if s.get("passed"):
                    runs_passed += 1
            except Exception:
                pass

    hook_events = 0
    sessions_file = FLYWHEEL_DIR / "sessions.jsonl"
    if sessions_file.is_file():
        hook_events = sum(1 for _ in sessions_file.open())

    brain_health = _brain_request("/health", timeout_s=2.0)
    return {
        "omlx_healthy": omlx_ok,
        "omlx_error": omlx_err,
        "live_models": models,
        "default_model": DEFAULT_MODEL,
        "active_harness": (
            f"{harness_v1.HARNESS_VERSION}+hu1"
            if DEFAULT_PRESERVE_REASONING
            else harness_v1.HARNESS_VERSION
        ),
        "preserve_reasoning": DEFAULT_PRESERVE_REASONING,
        "flywheel_mcp_runs": runs_total,
        "flywheel_mcp_passed": runs_passed,
        "flywheel_hook_events": hook_events,
        "personal_brain_healthy": bool(brain_health and brain_health.get("status") == "ok"),
        "personal_brain_url": DEFAULT_BRAIN_URL,
        "personal_brain_facts_active": (brain_health or {}).get("facts_active", 0),
    }


class _BearerAuthASGI:
    """Minimal ASGI fail-closed Bearer-token guard for LAN Streamable HTTP access."""

    def __init__(self, app: Any, expected_token: str, *, allow_no_auth: bool = False) -> None:
        self._app = app
        self._expected = expected_token
        self._allow_no_auth = allow_no_auth

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            path = scope.get("path", "")
            if path == "/health":
                payload = json.dumps(
                    {
                        "status": "ok",
                        "service": "local-harness-mcp",
                    }
                ).encode()
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(payload)).encode()),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": payload})
                return

            if path.startswith("/.well-known/"):
                body = b'{"error":"not_found"}'
                await send(
                    {
                        "type": "http.response.start",
                        "status": 404,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode()),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": body})
                return

            if not self._allow_no_auth and not self._expected:
                body = b'{"error":"authentication_not_configured"}'
                await send(
                    {
                        "type": "http.response.start",
                        "status": 503,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode()),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": body})
                return

            if not self._allow_no_auth:
                headers = {
                    k.decode("latin1").lower(): v.decode("latin1")
                    for k, v in scope.get("headers", [])
                }
                auth = headers.get("authorization", "")
                provided = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
                if not hmac.compare_digest(provided, self._expected):
                    body = b'{"error":"unauthorized","detail":"Provide Authorization: Bearer <omlx_api_key>"}'
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 401,
                            "headers": [
                                (b"content-type", b"application/json"),
                                (b"www-authenticate", b"Bearer"),
                                (b"content-length", str(len(body)).encode()),
                            ],
                        }
                    )
                    await send({"type": "http.response.body", "body": body})
                    return

        await self._app(scope, receive, send)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local M5 Pro Harness MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport: stdio (local Antigravity) or streamable-http (LAN)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    env_port = os.environ.get("M5_HARNESS_MCP_PORT", "").strip()
    parser.add_argument(
        "--port",
        type=int,
        default=int(env_port) if env_port else None,
        help="HTTP listen port (required for streamable-http, or set M5_HARNESS_MCP_PORT)",
    )
    parser.add_argument("--no-auth", action="store_true", help="Disable Bearer auth on HTTP")
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        if args.port is None:
            parser.error("streamable-http requires --port or M5_HARNESS_MCP_PORT (run deploy/bin/choose_ports.sh first).")
        import uvicorn

        allowed_hosts = [
            h.strip()
            for h in os.environ.get(
                "MCP_ALLOWED_HOSTS", "127.0.0.1:*,localhost:*,*.local:*,*.ts.net:*"
            ).split(",")
            if h.strip()
        ]
        starlette_app = mcp.streamable_http_app(
            streamable_http_path="/mcp",
            stateless_http=False,
            transport_security=TransportSecuritySettings(
                enable_dns_rebinding_protection=True,
                allowed_hosts=allowed_hosts,
            ),
        )
        token = "" if args.no_auth else _read_api_key()
        wrapped = _BearerAuthASGI(starlette_app, expected_token=token, allow_no_auth=bool(args.no_auth))
        uvicorn.run(wrapped, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
