"""
title: Personal Intelligence & Cognitive Memory (Personal-Brain)
author: local-m5
version: 2.0.0
description: Connects Open WebUI per-user isolation to the local Personal-Brain cognitive memory server (FTS5 + Qwen3 vectors + Bi-Temporal Graph + Honcho Persona Cards), falling back to Open WebUI Memories if unavailable.
"""

from __future__ import annotations

import logging
import os
import pathlib
from collections import defaultdict
from typing import Any, Optional

import aiohttp
from pydantic import BaseModel, Field

_LOGGER = logging.getLogger("openwebui.personal_intelligence")


def _read_api_key() -> str:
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


def _default_brain_url() -> str:
    url = os.environ.get("PERSONAL_BRAIN_URL", "").strip()
    if url:
        return url.rstrip("/")
    port = os.environ.get("M5_PERSONAL_BRAIN_PORT", "").strip()
    return f"http://127.0.0.1:{port}" if port else ""


class Filter:
    class Valves(BaseModel):
        priority: int = Field(default=5, description="Filter execution order")
        enabled: bool = Field(default=True, description="Enable Personal-Brain context injection & capture")
        brain_url: str = Field(
            default_factory=_default_brain_url,
            description="Personal-Brain HTTP URL (e.g. http://127.0.0.1:<M5_PERSONAL_BRAIN_PORT>)",
        )
        brain_api_key: str = Field(
            default="",
            description="Bearer token for Personal-Brain (optional; falls back to PERSONAL_BRAIN_API_KEY, OMLX_API_KEY, or ~/.omlx/api_key)",
        )
        recall_limit: int = Field(default=8, description="Max recalled facts/episodes")

    def __init__(self) -> None:
        self.valves = self.Valves()

    def _resolve_api_key(self) -> str:
        return (
            self.valves.brain_api_key.strip()
            or os.environ.get("PERSONAL_BRAIN_API_KEY", "").strip()
            or os.environ.get("OMLX_API_KEY", "").strip()
            or _read_api_key()
        )

    async def inlet(
        self,
        body: dict[str, Any],
        __user__: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        if not self.valves.enabled or not __user__ or not __user__.get("id"):
            return body
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return body

        user_id = str(__user__["id"])
        user_name = str(__user__.get("name") or "User")
        last_user = next(
            (_extract_text(m.get("content")) for m in reversed(messages) if m.get("role") == "user"),
            "",
        )

        directive = ""
        brain_url = self.valves.brain_url.strip().rstrip("/")
        key = self._resolve_api_key()
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"

        if brain_url:
            try:
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3.0)) as session:
                    async with session.post(
                        f"{brain_url}/api/v1/context",
                        json={"user_id": user_id, "user_name": user_name, "query": last_user[:1000], "limit": self.valves.recall_limit},
                        headers=headers,
                    ) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            directive = str(data.get("context_block") or "")
                        else:
                            _LOGGER.warning("Personal-Brain /api/v1/context returned HTTP %s", resp.status)
            except Exception as exc:
                _LOGGER.warning("Personal-Brain /api/v1/context failed: %s", exc)
                directive = ""

        # Fallback to native Open WebUI Memories if Personal-Brain service unreachable
        if not directive:
            try:
                from open_webui.models.memories import Memories

                memories = await Memories.get_memories_by_user_id(user_id)
            except Exception as exc:
                _LOGGER.debug("Native Open WebUI Memories fallback unavailable: %s", exc)
                memories = []
            grouped: dict[str, list[str]] = defaultdict(list)
            for m in (memories or [])[:30]:
                path = (getattr(m, "path", None) or "general").strip("/")
                c = (getattr(m, "content", None) or "").strip()
                if c:
                    grouped[path].append(c)
            lines = ["<personal_intelligence>", f"Active user: {user_name}"]
            for path in sorted(grouped.keys()):
                lines.append(f"- [{path}] {'; '.join(grouped[path])}")
            lines.append("</personal_intelligence>")
            directive = "\n".join(lines)

        new_msgs = list(messages)
        if new_msgs and new_msgs[0].get("role") == "system":
            sys_c = str(new_msgs[0].get("content") or "")
            if "<personal_intelligence>" not in sys_c:
                new_msgs[0] = {**new_msgs[0], "content": sys_c.rstrip() + "\n\n" + directive}
        else:
            new_msgs.insert(0, {"role": "system", "content": directive})
        body["messages"] = new_msgs
        return body

    async def outlet(
        self,
        body: dict[str, Any],
        __user__: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        if not self.valves.enabled or not __user__ or not __user__.get("id"):
            return body
        messages = body.get("messages")
        if not isinstance(messages, list) or len(messages) < 1:
            return body

        last_user = next(
            (_extract_text(m.get("content")) for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        last_asst = next(
            (_extract_text(m.get("content")) for m in reversed(messages) if m.get("role") == "assistant"),
            "",
        )
        if len(last_user.strip()) < 8:
            return body

        # Extract immediately when user states explicit memory/watchlist/preference intent;
        # otherwise retain episode immediately and let Sleep-Time Dreamer consolidate cleanly.
        low = last_user.lower()
        extract_now = any(
            k in low
            for k in (
                "remember", "watchlist", "portfolio", "sold ", "bought ", "prefer",
                "my background", "i work on", "i am a", "i'm a", "my stock",
            )
        )
        episode_text = f"User: {last_user[:1800]}\nAssistant: {last_asst[:1200]}"
        key = self._resolve_api_key()
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"

        brain_url = self.valves.brain_url.strip().rstrip("/")
        if not brain_url:
            return body
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2.0)) as session:
                async with session.post(
                    f"{brain_url}/api/v1/turn",
                    json={
                        "user_id": str(__user__["id"]),
                        "content": episode_text,
                        "source": "openwebui",
                        "extract_now": extract_now,
                    },
                    headers=headers,
                ) as resp:
                    if resp.status >= 400:
                        _LOGGER.warning("Personal-Brain /api/v1/turn returned HTTP %s", resp.status)
        except Exception as exc:
            _LOGGER.warning("Personal-Brain /api/v1/turn failed: %s", exc)
        return body
