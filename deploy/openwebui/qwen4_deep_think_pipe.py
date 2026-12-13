"""
title: Multi-Pass Answer Refinement (Confidence-Gated)
author: local-m5
version: 1.1.0
description: Optional multi-pass answer refinement over oMLX: single pass when initial self-audit succeeds, parallel bounded refinement candidates when uncertain.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import pathlib
import re
from typing import Any, Callable, Optional

import aiohttp
from pydantic import BaseModel, Field


def _read_omlx_key() -> str:
    p = pathlib.Path(str(pathlib.Path.home() / ".omlx" / "api_key"))
    return p.read_text().strip() if p.exists() else ""


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p)
    return str(content or "")


def _default_base_url() -> str:
    url = os.environ.get("OMLX_BASE_URL", "").strip()
    if url:
        return url.rstrip("/")
    port = os.environ.get("M5_OMLX_PORT", "").strip()
    return f"http://127.0.0.1:{port}/v1" if port else ""


class Pipe:
    class Valves(BaseModel):
        BASE_URL: str = Field(
            default_factory=_default_base_url,
            description="oMLX OpenAI API URL (e.g. http://127.0.0.1:<M5_OMLX_PORT>/v1)",
        )
        OMLX_API_KEY: str = Field(
            default="",
            description="oMLX Bearer token (optional; falls back to OMLX_API_KEY env var or ~/.omlx/api_key)",
        )
        DRAFT_MODEL: str = Field(default="qwen4-35b-a3b-oq4e")
        JUDGE_MODEL: str = Field(default="qwen4-35b-a3b-oq4e")
        CONFIDENCE_THRESHOLD: int = Field(
            default=8,
            description="Escalate to parallel refinement when initial rubric confidence (1-10) is below this threshold",
        )
        DRAFT_THINKING_BUDGET: int = Field(default=1536)
        DEEP_THINKING_BUDGET: int = Field(default=2048)
        DIVERSE_SAMPLES: int = Field(default=2, description="Parallel verification candidates on escalation")
        ENABLE_FOOTER: bool = Field(default=True, description="Append compact multi-pass badge")

    def __init__(self) -> None:
        self.valves = self.Valves()
        self._sem = asyncio.BoundedSemaphore(2)

    def _resolve_api_key(self) -> str:
        return (
            self.valves.OMLX_API_KEY.strip()
            or os.environ.get("OMLX_API_KEY", "").strip()
            or _read_omlx_key()
        )

    async def _chat(
        self,
        session: aiohttp.ClientSession,
        model: str,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        thinking_budget: int = 1024,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        key = self._resolve_api_key()
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "thinking_budget": thinking_budget,
        }
        if tools:
            payload["tools"] = tools
        base_url = self.valves.BASE_URL.strip().rstrip("/")
        if not base_url:
            raise RuntimeError("Configure BASE_URL in Pipe Valves or set OMLX_BASE_URL / M5_OMLX_PORT.")
        async with self._sem:
            async with session.post(f"{base_url}/chat/completions", json=payload, headers=headers) as resp:
                resp.raise_for_status()
                return await resp.json()

    async def _run_draft_with_tools(
        self,
        session: aiohttp.ClientSession,
        messages: list[dict[str, Any]],
        tools_specs: list[dict[str, Any]] | None,
        tools_registry: dict[str, Any],
        emit: Callable[[str, bool], Any],
    ) -> tuple[str, list[str]]:
        convo = list(messages)
        used_tools: list[str] = []
        for step in range(4):
            res = await self._chat(
                session,
                self.valves.DRAFT_MODEL,
                convo,
                temperature=0.0,
                max_tokens=2048,
                thinking_budget=self.valves.DRAFT_THINKING_BUDGET,
                tools=tools_specs if tools_specs else None,
            )
            msg = res["choices"][0]["message"]
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls or not tools_registry:
                return str(msg.get("content") or ""), used_tools

            convo.append({"role": "assistant", "content": msg.get("content"), "tool_calls": tool_calls})
            for tc in tool_calls:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                used_tools.append(tname)
                await emit(f"Running tool `{tname}`...", False)
                entry = tools_registry.get(tname)
                if not entry or not entry.get("callable"):
                    out_str = json.dumps({"error": f"Tool {tname} unavailable in Pipe"})
                else:
                    try:
                        parsed = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        res = entry["callable"](**parsed)
                        out = await res if inspect.isawaitable(res) else res
                        out_str = out if isinstance(out, str) else json.dumps(out, default=str)
                    except Exception as exc:
                        out_str = json.dumps({"error": str(exc)})
                convo.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id") or f"call_{step}_{tname}",
                        "content": out_str[:12000],
                    }
                )
        # Final synthesis after max tool steps
        final_res = await self._chat(
            session,
            self.valves.DRAFT_MODEL,
            convo,
            temperature=0.0,
            max_tokens=2048,
            thinking_budget=self.valves.DRAFT_THINKING_BUDGET,
        )
        return str(final_res["choices"][0]["message"].get("content") or ""), used_tools

    async def pipe(
        self,
        body: dict[str, Any],
        __user__: Optional[dict[str, Any]] = None,
        __event_emitter__: Optional[Callable[[dict], Any]] = None,
        __tools__: Optional[dict[str, Any]] = None,
    ) -> str:
        async def emit(desc: str, done: bool = False) -> None:
            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": desc, "done": done}})

        messages = list(body.get("messages") or [])
        last_user = next(
            (_extract_text(m.get("content")) for m in reversed(messages) if m.get("role") == "user"),
            "",
        )

        # Build OpenAI tool specs if Open WebUI supplied bound tools
        tools_registry = __tools__ or {}
        tools_specs = (
            [{"type": "function", "function": t["spec"]} for t in tools_registry.values() if isinstance(t, dict) and t.get("spec")]
            if tools_registry
            else None
        )

        timeout = aiohttp.ClientTimeout(total=180)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            await emit("Drafting initial response (Pass 1)...", False)
            draft, used_tools = await self._run_draft_with_tools(
                session, messages, tools_specs, tools_registry, emit
            )

            # Fast path for trivial greetings / tiny messages
            if len(last_user.strip()) < 16 and not used_tools:
                await emit("Ready", True)
                return draft

            # Confidence & Verification Audit
            await emit("Checking answer confidence & edge cases...", False)
            audit_msgs = [
                {
                    "role": "system",
                    "content": (
                        "You are a strict verification critic. Rate whether the candidate answer is completely accurate, "
                        "logically/mathematically sound, covers edge cases, and directly satisfies the user request. "
                        "Reply ONLY with valid JSON: "
                        '{"confidence": <int 1..10>, "satisfactory": <true|false>, "critique": "<1-2 concise sentences of flaws or gaps, or None>"}'
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"User question:\n{last_user[:4000]}\n\n"
                        f"Tools called during draft: {used_tools or 'None'}\n\n"
                        f"Candidate answer:\n{draft[:6000]}"
                    ),
                },
            ]
            audit_res = await self._chat(
                session,
                self.valves.JUDGE_MODEL,
                audit_msgs,
                temperature=0.0,
                max_tokens=384,
                thinking_budget=512,
            )
            raw_audit = str(audit_res["choices"][0]["message"].get("content") or "").strip()
            confidence = 7
            satisfactory = False
            critique = ""
            m = re.search(r"\{.*\}", raw_audit, re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    confidence = int(parsed.get("confidence", 7))
                    satisfactory = bool(parsed.get("satisfactory", False))
                    critique = str(parsed.get("critique") or "").strip()
                except Exception:
                    pass

            if satisfactory and confidence >= self.valves.CONFIDENCE_THRESHOLD:
                await emit(f"Checked on 1st pass (self-rating {confidence}/10)", True)
                if self.valves.ENABLE_FOOTER:
                    return f"{draft}\n\n---\n*Multi-Pass Answer Refinement: 1 pass (self-rating {confidence}/10)*"
                return draft

            # Escalate: sample parallel diverse improvements guided by the critique
            n_cand = max(1, min(self.valves.DIVERSE_SAMPLES, 3))
            await emit(
                f"Self-rating {confidence}/10 — running {n_cand} refinement candidates...",
                False,
            )
            refine_prompt = (
                f"A strict critic reviewed an initial draft and rated it {confidence}/10 with critique:\n"
                f"{critique or 'Check math, completeness, and edge cases carefully.'}\n\n"
                "Re-solve the original request from scratch carefully, fixing every flaw and avoiding hand-waving."
            )
            cand_msgs = [*messages, {"role": "assistant", "content": draft}, {"role": "user", "content": refine_prompt}]
            cand_tasks = [
                self._chat(
                    session,
                    self.valves.DRAFT_MODEL,
                    cand_msgs,
                    temperature=0.35,
                    max_tokens=2048,
                    thinking_budget=self.valves.DEEP_THINKING_BUDGET,
                )
                for _ in range(n_cand)
            ]
            cand_resps = await asyncio.gather(*cand_tasks, return_exceptions=True)
            valid_cands = [
                str(r["choices"][0]["message"].get("content") or "")
                for r in cand_resps
                if isinstance(r, dict) and r.get("choices")
            ]
            candidates = [draft] + [c for c in valid_cands if c]
            if len(candidates) <= 1:
                await emit("Refinement calls failed; returning initial draft", True)
                return draft

            await emit("Comparing candidates & synthesizing best refined answer...", False)
            numbered = "\n\n".join(f"=== Candidate {i} ===\n{c[:4500]}" for i, c in enumerate(candidates))
            judge_msgs = [
                {
                    "role": "system",
                    "content": (
                        "You are an expert reviewer selecting and synthesizing the single best answer. "
                        "Inspect all candidates against the user question and critic feedback, resolve any contradictions, "
                        "and output the strongest, clearest, completely accurate final response directly (do NOT mention 'Candidate 0/1/2')."
                    ),
                },
                {
                    "role": "user",
                    "content": f"User question:\n{last_user[:4000]}\n\nCritic note on Candidate 0:\n{critique}\n\n{numbered}",
                },
            ]
            try:
                final_res = await self._chat(
                    session,
                    self.valves.JUDGE_MODEL,
                    judge_msgs,
                    temperature=0.0,
                    max_tokens=2048,
                    thinking_budget=self.valves.DEEP_THINKING_BUDGET,
                )
                final_answer = str(final_res["choices"][0]["message"].get("content") or draft)
            except Exception:
                final_answer = candidates[-1] or draft
            await emit(f"Refined across {len(candidates)} candidates", True)
            if self.valves.ENABLE_FOOTER:
                return (
                    f"{final_answer}\n\n---\n"
                    f"*Multi-Pass Answer Refinement: Escalated from {confidence}/10 -> {len(candidates)} candidates*"
                )
            return final_answer
