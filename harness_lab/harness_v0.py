"""Baseline v0 coding & ML agent harness (minimal single-agent tool loop).

This file is intentionally lean and self-contained so Meta-Harness RSI cycles
can snapshot, inspect, diff, and evolve it cleanly across versions.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from harness_lab.client import LocalLLMClient
from harness_lab.tools import TOOL_SCHEMAS, WorkspaceTools

HARNESS_VERSION = "v0-baseline"

SYSTEM_PROMPT = """You are an expert Python software and machine learning engineer working in an isolated local workspace.
You have tools to list files, read files, edit files, write files, and run shell commands.

Guidelines:
- Inspect the relevant files before editing.
- Make minimal, clean, well-tested changes that strictly satisfy the task requirements.
- Run the relevant tests or verification commands using `run_shell` to verify your work before finishing.
- When you are confident the task is complete and verified, stop calling tools and provide a concise final summary.
"""


@dataclass
class AgentRunResult:
    harness_version: str
    final_message: str
    turns: int
    tool_calls_count: int
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    reasoning_tokens: int
    wall_time_s: float
    stop_reason: str
    trace: list[dict[str, Any]] = field(default_factory=list)


def run_agent(
    task_prompt: str,
    tools: WorkspaceTools,
    client: LocalLLMClient,
    *,
    max_turns: int = 16,
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> AgentRunResult:
    t0 = time.perf_counter()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task_prompt},
    ]
    trace: list[dict[str, Any]] = [{"event": "init", "harness_version": HARNESS_VERSION, "task_prompt": task_prompt}]

    total_prompt = 0
    total_comp = 0
    total_cached = 0
    total_reason = 0
    total_tool_calls = 0
    final_message = ""
    stop_reason = "max_turns"

    for turn in range(1, max_turns + 1):
        resp = client.chat(
            messages,
            tools=TOOL_SCHEMAS,
            temperature=temperature,
            max_tokens=max_tokens,
        )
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

        if not resp.tool_calls:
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
                output = tools.execute(tool_name, args)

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
