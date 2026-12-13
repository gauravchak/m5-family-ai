"""OpenAI-compatible client for local oMLX / Splash with full telemetry capture."""

from __future__ import annotations

import json
import os
import pathlib
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMResponse:
    content: str
    reasoning: str
    tool_calls: list[dict[str, Any]]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    reasoning_tokens: int
    latency_s: float
    raw_usage: dict[str, Any] = field(default_factory=dict)


def default_omlx_url() -> str:
    url = os.environ.get("OMLX_BASE_URL", "").strip()
    if url:
        return url.rstrip("/")
    port = os.environ.get("M5_OMLX_PORT", "").strip()
    return f"http://127.0.0.1:{port}/v1" if port else ""


class LocalLLMClient:
    """Thin stdlib client targeting oMLX/Splash /v1/chat/completions."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str = "qwen4-35b-a3b-oq4e",
        timeout_s: int | None = None,
    ) -> None:
        resolved = (base_url or default_omlx_url()).rstrip("/")
        if not resolved:
            raise ValueError("Missing oMLX base URL: pass base_url=... or set OMLX_BASE_URL / M5_OMLX_PORT.")
        self.base_url = resolved
        if api_key is None:
            api_key = os.environ.get("OMLX_API_KEY")
        if not api_key:
            key_path = pathlib.Path.home() / ".omlx" / "api_key"
            if key_path.exists():
                api_key = key_path.read_text().strip()
        self.api_key = api_key or "local"
        self.model = model
        self.timeout_s = int(timeout_s if timeout_s is not None else os.environ.get("HARNESS_LLM_TIMEOUT_S", "360"))

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        extra_body: dict[str, Any] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if extra_body:
            payload.update(extra_body)

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM HTTP {exc.code}: {err_body[:500]}") from exc
        dt = time.perf_counter() - t0

        choice = (body.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = body.get("usage") or {}
        p_det = usage.get("prompt_tokens_details") or {}
        c_det = usage.get("completion_tokens_details") or {}
        return LLMResponse(
            content=msg.get("content") or "",
            reasoning=msg.get("reasoning_content") or msg.get("reasoning") or "",
            tool_calls=msg.get("tool_calls") or [],
            finish_reason=choice.get("finish_reason") or "",
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            cached_tokens=int(p_det.get("cached_tokens") or 0),
            reasoning_tokens=int(c_det.get("reasoning_tokens") or 0),
            latency_s=round(dt, 3),
            raw_usage=usage,
        )
