"""CLI evaluation runner for Harness Lab."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib
import inspect
import pathlib
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any

from harness_lab.client import LocalLLMClient, default_omlx_url
from harness_lab.sandbox import TaskSpec, open_sandbox
from harness_lab.tools import WorkspaceTools
from harness_lab.trace_store import TraceStore


def load_all_tasks() -> list[TaskSpec]:
    from tasks.paper_research_tasks import get_tasks as get_research
    from tasks.public_tasks import get_tasks as get_public

    tasks = [*get_public(), *get_research()]
    try:
        from tasks.custom_tasks import get_tasks as get_custom
    except ModuleNotFoundError as exc:
        if exc.name != "tasks.custom_tasks":
            raise
    else:
        tasks.extend(get_custom())
    return tasks


def run_single_attempt(
    task: TaskSpec,
    attempt_idx: int,
    harness_mod: Any,
    *,
    model: str,
    base_url: str | None,
    max_turns: int,
    temperature: float,
    thinking_budget: int | None,
    max_tokens: int,
    store: TraceStore,
) -> dict[str, Any]:
    client = LocalLLMClient(base_url=base_url, model=model)
    with open_sandbox(task) as sb:
        tools = WorkspaceTools(sb.workdir, python_bin=task.python_bin, extra_env=sb.extra_env)
        sig_params = inspect.signature(harness_mod.run_agent).parameters
        kwargs: dict[str, Any] = {"max_turns": max_turns, "temperature": temperature}
        if "thinking_budget" in sig_params and thinking_budget is not None:
            kwargs["thinking_budget"] = thinking_budget
        if "max_tokens" in sig_params:
            kwargs["max_tokens"] = max_tokens
        agent_res = harness_mod.run_agent(
            task.prompt,
            tools,
            client,
            **kwargs,
        )
        t_ver = time.perf_counter()
        if task.verify_fn is not None:
            passed, verify_log, verify_metrics = task.verify_fn(sb.workdir, task.python_bin, sb.extra_env)
        else:
            passed, verify_log, verify_metrics = False, "No verifier configured", {}
        verify_s = round(time.perf_counter() - t_ver, 3)
        patch_diff = sb.git_diff()

    record = {
        "task_id": task.task_id,
        "tier": task.tier,
        "split": task.split,
        "category": task.category,
        "ml_check": task.ml_check,
        "attempt": attempt_idx,
        "passed": bool(passed),
        "turns": agent_res.turns,
        "tool_calls_count": agent_res.tool_calls_count,
        "prompt_tokens": agent_res.prompt_tokens,
        "completion_tokens": agent_res.completion_tokens,
        "cached_tokens": agent_res.cached_tokens,
        "reasoning_tokens": agent_res.reasoning_tokens,
        "wall_time_s": agent_res.wall_time_s,
        "verify_time_s": verify_s,
        "stop_reason": agent_res.stop_reason,
        "verify_metrics": verify_metrics,
    }
    store.save_attempt(
        split=task.split,
        task_id=task.task_id,
        attempt_idx=attempt_idx,
        result_record=record,
        trace=agent_res.trace,
        patch_diff=patch_diff,
        verify_log=verify_log,
    )
    status = "PASS" if passed else "FAIL"
    print(
        f"[{status}] {task.task_id}#a{attempt_idx} ({task.split}/{task.tier}) "
        f"turns={agent_res.turns} tools={agent_res.tool_calls_count} "
        f"tok={agent_res.prompt_tokens}+{agent_res.completion_tokens} "
        f"cached={agent_res.cached_tokens} wall={agent_res.wall_time_s}s",
        flush=True,
    )
    return record


_INFRA_ERROR_MARKERS = (
    "ModuleNotFoundError:",
    "No module named 'pytest'",
    "command not found",
    "can't open file",
)


def dry_check_tasks(tasks: list[TaskSpec]) -> int:
    """Confirm every task sandbox initializes cleanly and fails BEFORE any agent edits."""
    failures = 0
    for task in tasks:
        t0 = time.perf_counter()
        try:
            with open_sandbox(task) as sb:
                assert task.verify_fn is not None
                passed, log, _ = task.verify_fn(sb.workdir, task.python_bin, sb.extra_env)
            dt = time.perf_counter() - t0
            first_line = (log.strip().splitlines() or [""])[-1][:110]
            if passed:
                print(f"[BAD-ALREADY-PASS] {task.task_id} ({dt:.2f}s) — task must fail before edits!")
                failures += 1
            elif any(marker in log for marker in _INFRA_ERROR_MARKERS):
                print(f"[INFRA-ERROR]      {task.task_id:30s} ({task.split:7s}/{task.tier:10s}) {dt:.2f}s | {first_line}")
                failures += 1
            else:
                print(f"[OK-FAILS-INIT]    {task.task_id:30s} ({task.split:7s}/{task.tier:10s}) {dt:.2f}s | {first_line}")
        except Exception as exc:
            print(f"[ERROR]            {task.task_id}: {exc}")
            failures += 1
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Harness Lab evaluation runner")
    parser.add_argument("--harness", default="harness_lab.harness_v0", help="Python module path of harness")
    parser.add_argument("--model", default="qwen4-35b-a3b-oq4e", help="oMLX model ID")
    parser.add_argument("--base-url", default=None, help="OpenAI API base URL (or set OMLX_BASE_URL / M5_OMLX_PORT)")
    parser.add_argument("--split", choices=["dev", "heldout", "all"], default="all")
    parser.add_argument("--tier", choices=["public", "research", "custom", "all"], default="all")
    parser.add_argument("--tasks", nargs="*", default=None, help="Specific task IDs to run")
    parser.add_argument("--k", type=int, default=1, help="Attempts per task (pass@k)")
    parser.add_argument("--max-turns", type=int, default=22)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--thinking-budget", type=int, default=1536)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--sample-temp", type=float, default=0.35, help="Temperature for attempts 1..k-1 when k>1 (Best-of-N)")
    parser.add_argument("--concurrency", type=int, default=2, help="Parallel task workers (Splash supports 4)")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing --run-id directory")
    parser.add_argument("--dry-check", action="store_true", help="Verify all tasks start cleanly in failing state")
    args = parser.parse_args()

    all_tasks = load_all_tasks()
    selected = [
        t
        for t in all_tasks
        if (args.split == "all" or t.split == args.split)
        and (args.tier == "all" or t.tier == args.tier)
        and (not args.tasks or t.task_id in args.tasks)
    ]
    if not selected:
        print("No tasks matched filters.", file=sys.stderr)
        sys.exit(1)

    if args.dry_check:
        bad = dry_check_tasks(selected)
        sys.exit(1 if bad else 0)

    resolved_base_url = (args.base_url or default_omlx_url()).rstrip("/")
    if not resolved_base_url:
        parser.error("Pass --base-url or set OMLX_BASE_URL / M5_OMLX_PORT before running an evaluation.")

    harness_mod = importlib.import_module(args.harness)
    store = TraceStore(pathlib.Path(args.runs_dir), run_id=args.run_id, overwrite=args.overwrite)
    snap_files = [pathlib.Path(harness_mod.__file__)]
    tools_v1_path = pathlib.Path(harness_mod.__file__).parent / "tools_v1.py"
    if tools_v1_path.is_file():
        snap_files.append(tools_v1_path)
    store.snapshot_harness(snap_files)

    jobs = [(task, idx) for task in selected for idx in range(args.k)]
    print(
        f"Starting {store.run_id}: harness={harness_mod.HARNESS_VERSION} model={args.model} "
        f"tasks={len(selected)} k={args.k} concurrency={args.concurrency}",
        flush=True,
    )

    def _safe_run(task: TaskSpec, idx: int) -> dict[str, Any]:
        temp = args.temperature if idx == 0 else args.sample_temp
        try:
            return run_single_attempt(
                task,
                idx,
                harness_mod,
                model=args.model,
                base_url=args.base_url,
                max_turns=args.max_turns,
                temperature=temp,
                thinking_budget=args.thinking_budget,
                max_tokens=args.max_tokens,
                store=store,
            )
        except Exception as exc:
            err_rec = {
                "task_id": task.task_id,
                "tier": task.tier,
                "split": task.split,
                "category": task.category,
                "ml_check": task.ml_check,
                "attempt": idx,
                "passed": False,
                "turns": 0,
                "tool_calls_count": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "reasoning_tokens": 0,
                "wall_time_s": 0.0,
                "verify_time_s": 0.0,
                "stop_reason": f"runner_error:{type(exc).__name__}",
                "verify_metrics": {},
            }
            store.save_attempt(
                split=task.split,
                task_id=task.task_id,
                attempt_idx=idx,
                result_record=err_rec,
                trace=[],
                patch_diff="",
                verify_log=f"Runner exception: {exc}",
            )
            print(f"[ERR ] {task.task_id}#a{idx} ({task.split}/{task.tier}) {type(exc).__name__}: {exc}", flush=True)
            return err_rec

    records: list[dict[str, Any]] = []
    if args.concurrency <= 1:
        for task, idx in jobs:
            records.append(_safe_run(task, idx))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [pool.submit(_safe_run, task, idx) for task, idx in jobs]
            for fut in concurrent.futures.as_completed(futs):
                records.append(fut.result())

    records.sort(key=lambda r: (r["tier"], r["split"], r["task_id"], r["attempt"]))
    try:
        harness_sha256 = hashlib.sha256(pathlib.Path(harness_mod.__file__).read_bytes()).hexdigest()
    except Exception:
        harness_sha256 = "unknown"
    try:
        repo_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        repo_commit = "unknown"
    summary = store.write_summary(
        metadata={
            "harness_module": args.harness,
            "harness_version": harness_mod.HARNESS_VERSION,
            "harness_sha256": harness_sha256,
            "model": args.model,
            "base_url": resolved_base_url,
            "k": args.k,
            "max_turns": args.max_turns,
            "thinking_budget": args.thinking_budget,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "sample_temp": args.sample_temp,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "repo_commit": repo_commit,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
        records=records,
    )
    print(f"\nScorecard written to: {store.run_dir / 'scorecard.md'}")
    print((store.run_dir / "scorecard.md").read_text())


if __name__ == "__main__":
    main()
