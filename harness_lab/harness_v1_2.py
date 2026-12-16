"""v1.2 Harness: Adaptive Thinking Budget + Symmetry/Numerical Invariant Prompting.

Built strictly from `dev/` trace audits of `v1` and `v1.1` (never touching `heldout/`):
  - Keeps `v1`'s lean system prompt & `WorkspaceToolsV1` AST/ripgrep/EDG tools intact.
  - Adds a 1-line numerical/symmetry invariant verification instruction (directly
    targeting silent invariant bugs).
  - Adapts `thinking_budget` dynamically: runs at `thinking_budget` by default, and
    bumps up (`min(max_tokens // 2, int(thinking_budget * 1.75))`) only after a length
    truncation or loop-guard nudge so fast tasks stay fast and hard tasks get headroom.
"""

from __future__ import annotations

import json
import time
from typing import Any

from harness_lab.client import LocalLLMClient
from harness_lab.harness_v0 import AgentRunResult
from harness_lab.tools import WorkspaceTools
from harness_lab.tools_v1 import TOOL_SCHEMAS_V1, WorkspaceToolsV1

HARNESS_VERSION = "v1.2-adaptive-budget-guard"

SYSTEM_PROMPT_V1_2 = """You are an expert Python software and machine learning engineer working directly inside an isolated repository root.
`python` and `pytest` are already configured on PATH in the current working directory — NEVER `cd /home/user` or invent external paths.

Workflow:
1. Locate code fast: use `outline_file` and `search_code` before reading long files so you jump straight to exact line ranges.
2. Plan briefly (keep reasoning concise — do NOT overthink before emitting tool calls), then implement clean, minimal edits with `edit_file` or `write_file`.
3. Verify rigorously via `run_shell` AFTER your final edit:
   - Run the existing unit/pytest tests mentioned in the prompt.
   - For ML/PyTorch or algorithmic tasks, also run a quick inline `python -c` sanity check verifying:
     * Exact tensor shapes, broadcasting axes, and non-negative padding/masking sentinels (`< 0` / `-inf`),
     * Strict causal / non-leakage masks and permutation/symmetry invariants (e.g. suit relabeling, temperature/ref scaling, tie cases),
     * Finite loss and non-zero gradients flowing into ALL newly added parameters,
     * Every requested function name, signature, return dict key, and edge case.
4. Only give your final summary once all tests and checks exit with `exit_code=0`.
"""


def run_agent(
    task_prompt: str,
    tools: WorkspaceTools,
    client: LocalLLMClient,
    *,
    max_turns: int = 24,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    thinking_budget: int = 1024,
    wall_budget_s: float = 360.0,
    preserve_reasoning: bool = True,
) -> AgentRunResult:
    v1_tools = WorkspaceToolsV1(
        tools.root,
        python_bin=tools.python_bin,
        extra_env=tools.extra_env,
        max_output_chars=10000,
    )

    t0 = time.perf_counter()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT_V1_2},
        {"role": "user", "content": task_prompt},
    ]
    trace: list[dict[str, Any]] = [
        {
            "event": "init",
            "harness_version": HARNESS_VERSION,
            "base_thinking_budget": thinking_budget,
            "task_prompt": task_prompt,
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
    seen_calls_since_edit: set[str] = set()
    last_shell_output_since_edit: str | None = None
    last_edits_count = 0
    cur_thinking = thinking_budget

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
                extra_body={"thinking_budget": cur_thinking} if cur_thinking is not None else None,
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
                "thinking_budget": cur_thinking,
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
        if preserve_reasoning and resp.reasoning:
            assistant_msg["reasoning_content"] = resp.reasoning
        if resp.tool_calls:
            assistant_msg["tool_calls"] = resp.tool_calls
        messages.append(assistant_msg)

        # Escalate thinking_budget modestly on truncation or loop guards (keeping cap safe vs max_tokens)
        def _bump_thinking() -> None:
            nonlocal cur_thinking
            if cur_thinking is not None:
                cur_thinking = min(max_tokens // 2, max(cur_thinking, int(thinking_budget * 1.75)))

        if not resp.tool_calls and resp.finish_reason == "length":
            guard_nudges += 1
            _bump_thinking()
            nudge = (
                "[AutoHarness Guard] Your previous response hit max_tokens before emitting a tool call. "
                "Keep reasoning brief and emit your next tool call (`edit_file`, `write_file`, or `run_shell`) now."
            )
            trace.append({"event": "guard_nudge", "turn": turn, "reason": "length_truncation"})
            messages.append({"role": "user", "content": nudge})
            continue

        if not resp.tool_calls:
            if v1_tools.edits_made == 0 and guard_nudges < 3:
                guard_nudges += 1
                _bump_thinking()
                nudge = (
                    "[AutoHarness Guard] You have not edited or written any files yet. "
                    "Implement the requested changes using `edit_file` or `write_file`, then verify them with `run_shell`."
                )
                trace.append({"event": "guard_nudge", "turn": turn, "reason": "no_edits_made"})
                messages.append({"role": "user", "content": nudge})
                continue
            if v1_tools.edits_made > 0 and not v1_tools.verified_after_last_edit and guard_nudges < 3:
                guard_nudges += 1
                nudge = (
                    "[AutoHarness Guard] You edited files but have not run a passing (`exit_code=0`) verification command "
                    "via `run_shell` AFTER your latest edit. Run the unit tests and edge-case/invariant check now."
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
                if v1_tools.edits_made != last_edits_count:
                    seen_calls_since_edit.clear()
                    last_shell_output_since_edit = None
                    last_edits_count = v1_tools.edits_made
                    cur_thinking = thinking_budget  # reset once edit succeeds!

                call_sig = f"{tool_name}:{json.dumps(args, sort_keys=True)}"
                if tool_name in ("run_shell", "read_file", "search_code", "outline_file", "list_files") and call_sig in seen_calls_since_edit:
                    _bump_thinking()
                    output = (
                        f"[Loop Guard] You already ran this exact `{tool_name}` call without editing any files in between. "
                        "Do NOT repeat the same inspection — synthesize what you already learned and call `edit_file` / `write_file` now."
                    )
                    trace.append({"event": "guard_nudge", "turn": turn, "reason": "duplicate_tool_call"})
                else:
                    output = v1_tools.execute(tool_name, args)
                    if v1_tools.edits_made != last_edits_count:
                        seen_calls_since_edit.clear()
                        last_shell_output_since_edit = None
                        last_edits_count = v1_tools.edits_made
                        cur_thinking = thinking_budget
                    elif tool_name in ("run_shell", "read_file", "search_code", "outline_file", "list_files"):
                        seen_calls_since_edit.add(call_sig)
                        if tool_name == "run_shell":
                            if last_shell_output_since_edit is not None and output == last_shell_output_since_edit:
                                _bump_thinking()
                                output += (
                                    "\n\n[Loop Guard] This `run_shell` call produced the EXACT same output as your previous `run_shell` "
                                    "without any intervening file edits. STOP repeating diagnostic commands and proceed to `edit_file` now!"
                                )
                                trace.append({"event": "guard_nudge", "turn": turn, "reason": "repeat_shell_output"})
                            last_shell_output_since_edit = output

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
                    "content": output,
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
