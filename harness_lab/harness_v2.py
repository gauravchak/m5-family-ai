"""v2 Harness: Zero-Turn AST Prefetch + Exploration-Budget Guard + HarnessMM EDG.

Built directly from causal trace inspection of v1 across local
Apple Silicon open-weight models (dev/ traces only):
  1. Turn-0 EDG Prefetch: automatically injects compact AST outlines of any
     workspace .py files explicitly named in the task prompt (saves 2-4 read turns
     with zero LLM calls and 100% KV-prefix stability).
  2. Exploration-Budget Phase Guard: if edits_made == 0 by Turn 7, forces an
     immediate transition from reading to editing (eliminating long exploration
     loops seen on smaller or overly cautious local models).
  3. Turn-budget status footer appended to each new tool output (never mutating
     prior messages, preserving >90% KV cache hit rates).
  4. Anti-/home/user shell guard + AutoHarness length & completion guards +
     28-turn budget with 1536 thinking_budget and 360s per-task wall watchdog.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from harness_lab.client import LocalLLMClient
from harness_lab.harness_v0 import AgentRunResult
from harness_lab.tools import WorkspaceTools
from harness_lab.tools_v1 import TOOL_SCHEMAS_V1, WorkspaceToolsV1

HARNESS_VERSION = "v2.1-edg-phaseguard"

SYSTEM_PROMPT_V2 = """You are an expert Python software and machine learning engineer working directly inside an isolated repository root.
`python` and `pytest` are already configured on PATH in the current working directory — NEVER `cd /home/user` or invent external paths; always use relative paths from the repository root.

Disciplined Workflow (strictly respect your turn budget):
1. Fast Orientation (Turns 1-5): Use the prefetched AST outlines below, plus `search_code` and targeted `read_file` ranges, to inspect exact target lines AND how existing callers/tests pass inputs (e.g., primitive IDs vs structured tuples, tensor shapes, negative padding sentinels, named feature indices via `dict(zip(...))` instead of fragile magic indices).
2. Implement Early (by Turn 7): Keep thinking concise and apply clean, minimal edits via `edit_file` / `write_file`.
3. Verify Rigorously via `run_shell` AFTER your final edit:
   - Run all unit/pytest suites mentioned in the prompt.
   - On bug-fix tasks, NEVER stop the moment existing unit tests pass: audit EVERY line of the target function against the mathematical specification (existing tests often miss secondary bugs like wrong broadcast axes or sign flips).
   - Run a targeted `python -c` end-to-end smoke test covering EVERY new function/method/kwarg, edge case, and input type from the prompt.
   - For ML/PyTorch tasks, explicitly check:
     * Negative padding sentinels (e.g., `PAD_ITEM = -1`) MUST be clamped/remapped to a valid index before `nn.Embedding` and masked out afterwards,
     * Exact tensor shapes (always flatten 3D `[B, T, V]` logits to 2D `[-1, V]` and targets to `[-1]` before `F.cross_entropy`, and prefer simple direct tensor indexing `log_q[ids]` over complex `scatter`),
     * Broadcasting axes (`unsqueeze(0)` for column/key-indexed bias vs `unsqueeze(1)` for row/query-indexed bias),
     * Strict causal / non-leakage masks (future tokens cannot affect past positions; off-diagonal masks never mask the positive diagonal),
     * Finite loss and non-zero gradients into ALL newly added parameters.
4. Only finish once all tests and checks exit with `exit_code=0`.
"""


class WorkspaceToolsV2(WorkspaceToolsV1):
    """Adds anti-/home/user shell guard on top of WorkspaceToolsV1."""

    def _run_shell(self, command: str, timeout_s: int) -> str:
        if "/home/user" in command:
            return (
                "ERROR: Do not reference `/home/user`. You are already in the repository root "
                "with `python` and `pytest` on PATH. Re-run the command directly without `cd /home/user`."
            )
        return super()._run_shell(command, timeout_s)


def _prefetch_mentioned_outlines(task_prompt: str, tools: WorkspaceToolsV2) -> str:
    """HarnessMM zero-turn prefetch: attach compact AST outlines of mentioned .py files."""
    candidates = re.findall(r"[A-Za-z0-9_./-]+\.py", task_prompt)
    seen: list[str] = []
    blocks: list[str] = []
    for rel in candidates:
        rel_clean = rel.lstrip("./")
        if rel_clean in seen:
            continue
        seen.append(rel_clean)
        try:
            target = tools._safe_path(rel_clean)
        except ValueError:
            continue
        if target.is_file():
            outline = tools._outline_file(rel_clean)
            if not outline.startswith("ERROR:"):
                blocks.append(outline[:2500])
        if len(blocks) >= 3:
            break
    if not blocks:
        return ""
    return "\n\n---\n[HarnessMM Prefetched AST Outlines — jump straight to target lines with read_file]\n" + "\n\n".join(blocks)


def run_agent(
    task_prompt: str,
    tools: WorkspaceTools,
    client: LocalLLMClient,
    *,
    max_turns: int = 28,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    thinking_budget: int = 1536,
    wall_budget_s: float = 360.0,
    explore_budget_turns: int = 7,
) -> AgentRunResult:
    v2_tools = WorkspaceToolsV2(
        tools.root,
        python_bin=tools.python_bin,
        extra_env=tools.extra_env,
        max_output_chars=10000,
    )

    prefetched = _prefetch_mentioned_outlines(task_prompt, v2_tools)
    enriched_prompt = task_prompt + prefetched

    t0 = time.perf_counter()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT_V2},
        {"role": "user", "content": enriched_prompt},
    ]
    trace: list[dict[str, Any]] = [
        {
            "event": "init",
            "harness_version": HARNESS_VERSION,
            "task_prompt": task_prompt,
            "prefetched_chars": len(prefetched),
        }
    ]

    total_prompt = 0
    total_comp = 0
    total_cached = 0
    total_reason = 0
    total_tool_calls = 0
    final_message = ""
    stop_reason = "max_turns"
    guard_nudges = 0
    explore_nudged = False

    for turn in range(1, max_turns + 1):
        if (time.perf_counter() - t0) >= wall_budget_s:
            stop_reason = "wall_timeout"
            final_message = f"Reached wall_budget_s={wall_budget_s}s."
            break

        try:
            resp = client.chat(
                messages,
                tools=TOOL_SCHEMAS_V1,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body={"thinking_budget": thinking_budget} if thinking_budget is not None else None,
            )
        except Exception as exc:
            stop_reason = f"llm_error:{type(exc).__name__}"
            final_message = str(exc)
            trace.append({"event": "llm_error", "turn": turn, "error": str(exc)})
            break

        total_prompt += resp.prompt_tokens
        total_comp += resp.completion_tokens
        total_cached += resp.cached_tokens
        total_reason += resp.reasoning_tokens

        trace.append(
            {
                "event": "llm_turn",
                "turn": turn,
                "latency_s": resp.latency_s,
                "finish_reason": resp.finish_reason,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "cached_tokens": resp.cached_tokens,
                "reasoning_tokens": resp.reasoning_tokens,
                "content": resp.content,
                "reasoning": resp.reasoning,
                "tool_calls": resp.tool_calls,
            }
        )

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content or None}
        if resp.tool_calls:
            assistant_msg["tool_calls"] = resp.tool_calls
        messages.append(assistant_msg)

        # Guard 1: Never terminate on token-length truncation
        if not resp.tool_calls and resp.finish_reason == "length":
            guard_nudges += 1
            nudge = (
                f"[AutoHarness Guard | Turn {turn}/{max_turns}] Your previous turn hit max_tokens before emitting a tool call. "
                "Keep reasoning ultra-brief and immediately emit your next `edit_file`, `write_file`, or `run_shell` call."
            )
            trace.append({"event": "guard_nudge", "turn": turn, "reason": "length_truncation"})
            messages.append({"role": "user", "content": nudge})
            continue

        # Guard 2: AutoHarness Completion Guard
        if not resp.tool_calls:
            if v2_tools.edits_made == 0 and guard_nudges < 3:
                guard_nudges += 1
                nudge = (
                    f"[AutoHarness Guard | Turn {turn}/{max_turns}] You have not edited or written any files yet. "
                    "Implement the required changes NOW with `edit_file` or `write_file`, then verify with `run_shell`."
                )
                trace.append({"event": "guard_nudge", "turn": turn, "reason": "no_edits_made"})
                messages.append({"role": "user", "content": nudge})
                continue
            if v2_tools.edits_made > 0 and not v2_tools.verified_after_last_edit and guard_nudges < 3:
                guard_nudges += 1
                nudge = (
                    f"[AutoHarness Guard | Turn {turn}/{max_turns}] You edited files but have not run a passing (`exit_code=0`) "
                    "verification command via `run_shell` AFTER your latest edit. Run tests and verify all prompt requirements now."
                )
                trace.append({"event": "guard_nudge", "turn": turn, "reason": "unverified_after_edit"})
                messages.append({"role": "user", "content": nudge})
                continue

            final_message = resp.content
            stop_reason = "completed"
            break

        for tc in resp.tool_calls:
            total_tool_calls += 1
            fn = tc.get("function") or {}
            tool_name = fn.get("name", "")
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            except json.JSONDecodeError as exc:
                output = f"ERROR: Invalid JSON arguments for {tool_name}: {exc}"
                args = {"_raw": raw_args}
            else:
                output = v2_tools.execute(tool_name, args)

            # Append lightweight turn status footer to newest tool result (100% KV-cache friendly!)
            footer = f"\n[Status: turn {turn}/{max_turns} | edits={v2_tools.edits_made} | verified={v2_tools.verified_after_last_edit}]"
            if turn >= explore_budget_turns and v2_tools.edits_made == 0 and not explore_nudged:
                explore_nudged = True
                footer += (
                    "\n[Harness Phase Guard] You have spent enough turns exploring without editing. "
                    "STOP reading tangential files and begin implementing the required edits on your NEXT turn!"
                )
                trace.append({"event": "guard_nudge", "turn": turn, "reason": "exploration_budget"})

            trace.append(
                {
                    "event": "tool_result",
                    "turn": turn,
                    "tool_call_id": tc.get("id"),
                    "tool_name": tool_name,
                    "args": args,
                    "output": output,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id", f"call_{turn}_{total_tool_calls}"),
                    "name": tool_name,
                    "content": output + footer,
                }
            )
    else:
        final_message = "Reached max_turns without finishing."

    return AgentRunResult(
        harness_version=HARNESS_VERSION,
        final_message=final_message,
        turns=len([e for e in trace if e["event"] == "llm_turn"]),
        tool_calls_count=total_tool_calls,
        prompt_tokens=total_prompt,
        completion_tokens=total_comp,
        cached_tokens=total_cached,
        reasoning_tokens=total_reason,
        wall_time_s=round(time.perf_counter() - t0, 3),
        stop_reason=stop_reason,
        trace=trace,
    )
