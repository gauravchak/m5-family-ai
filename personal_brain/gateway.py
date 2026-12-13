"""OpenAI Chat Completions Brain Gateway.

Sits transparently in front of local `oMLX` and `Personal-Brain` so `POST /v1/chat/completions`
clients automatically receive `<personal_intelligence>` context injection and async turn retention
while `/v1/models` and other `/v1/*` endpoints pass through cleanly without memory mutation.
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import logging
import os
import pathlib
import stat
import threading
from collections.abc import Callable
from typing import Any

import httpx

from personal_brain.embeddings import default_omlx_url, read_api_key
from personal_brain.store import DEFAULT_ALIASES_PATH, validate_aliases

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("personal_brain.gateway")


def default_brain_url() -> str:
    url = os.environ.get("PERSONAL_BRAIN_URL", "").strip()
    if url:
        return url.rstrip("/")
    port = os.environ.get("M5_PERSONAL_BRAIN_PORT", "").strip()
    return f"http://127.0.0.1:{port}" if port else ""


DEFAULT_BRAIN_URL = default_brain_url()
DEFAULT_GATEWAY_USER = os.environ.get("PERSONAL_BRAIN_DEFAULT_USER", "default")
DEFAULT_KEYS_PATH = pathlib.Path(
    os.environ.get("PERSONAL_BRAIN_GATEWAY_KEYS", str(pathlib.Path.home() / ".personal-brain" / "gateway_keys.json"))
)

_HOP_BY_HOP_REQ_HEADERS = frozenset(
    {"host", "content-length", "connection", "transfer-encoding", "keep-alive", "accept-encoding", "authorization"}
)
_HOP_BY_HOP_RESP_HEADERS = frozenset(
    {"content-length", "connection", "transfer-encoding", "keep-alive", "content-encoding"}
)


def _extract_text(content: Any) -> str:
    """Extract plain text from string or OpenAI multimodal list content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "\n".join(p for p in parts if p)
    return ""


def _should_skip_memory(messages: list[dict[str, Any]], headers: dict[str, str], query_text: str) -> bool:
    if headers.get("x-brain-bypass", "").strip().lower() in ("1", "true", "yes"):
        return True
    if not query_text.strip():
        return True
    if query_text.lstrip().startswith("### Task:"):
        return True
    for msg in messages:
        if "<personal_intelligence>" in _extract_text(msg.get("content")):
            return True
    return False


def _inject_context(messages: list[dict[str, Any]], context_block: str) -> list[dict[str, Any]]:
    """Append `context_block` to existing system/developer message or prepend one."""
    out = [dict(m) for m in messages]
    for idx, msg in enumerate(out):
        if msg.get("role") in ("system", "developer"):
            existing = msg.get("content")
            if isinstance(existing, str):
                msg["content"] = f"{existing}\n\n{context_block}" if existing.strip() else context_block
                return out
            if isinstance(existing, list):
                msg["content"] = [*existing, {"type": "text", "text": f"\n\n{context_block}"}]
                return out
            break
    return [{"role": "system", "content": context_block}, *out]


class _JsonFileCache:
    """Thread-safe mtime cache with fail-closed reload semantics on malformed credential files."""

    def __init__(
        self,
        path: pathlib.Path | None,
        *,
        fail_closed_on_error: bool = True,
        validator: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self._path = path
        self._fail_closed = fail_closed_on_error
        self._validator = validator
        self._lock = threading.Lock()
        self._mtime: float = -1.0
        self._data: dict[str, Any] = {}

    def get(self) -> dict[str, Any]:
        if self._path is None:
            return {}
        with self._lock:
            if not self._path.is_file():
                self._data = {}
                self._mtime = -1.0
                return {}
            try:
                st = self._path.stat()
                if stat.S_IMODE(st.st_mode) & 0o077:
                    log.warning("Config file %s has permissive mode %o; recommend chmod 600.", self._path, stat.S_IMODE(st.st_mode))
                mtime = st.st_mtime
                if mtime != self._mtime:
                    loaded = json.loads(self._path.read_text(encoding="utf-8"))
                    if not isinstance(loaded, dict):
                        raise ValueError("Expected top-level JSON object")
                    if self._validator is not None:
                        loaded = self._validator(loaded)
                    self._data = loaded
                    self._mtime = mtime
            except Exception as exc:
                log.warning("Failed reloading %s: %s", self._path, exc)
                if self._fail_closed:
                    self._data = {}
                    self._mtime = -1.0
            return dict(self._data)


class BrainGatewayApp:
    """Pure ASGI OpenAI-compatible proxy with Personal-Brain recall and async turn capture."""

    def __init__(
        self,
        *,
        omlx_base_url: str | None = None,
        brain_base_url: str | None = None,
        master_api_key: str | None = None,
        keys_path: pathlib.Path | None = DEFAULT_KEYS_PATH,
        aliases_path: pathlib.Path | None = DEFAULT_ALIASES_PATH,
        default_user: str = DEFAULT_GATEWAY_USER,
        allow_no_auth: bool = False,
        omlx_transport: httpx.AsyncBaseTransport | None = None,
        brain_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        eff_omlx = omlx_base_url if omlx_base_url is not None else default_omlx_url()
        eff_brain = brain_base_url if brain_base_url is not None else default_brain_url()
        omlx_norm = eff_omlx.rstrip("/")
        self.omlx_root = omlx_norm[:-3] if omlx_norm.endswith("/v1") else omlx_norm
        self.brain_url = eff_brain.rstrip("/")
        self._master_key = read_api_key() if master_api_key is None else master_api_key
        self._allow_no_auth = allow_no_auth
        self._keys_cache = _JsonFileCache(keys_path, fail_closed_on_error=True)
        self._aliases_cache = _JsonFileCache(aliases_path, fail_closed_on_error=True, validator=validate_aliases)
        self._default_user = default_user
        self._omlx_transport = omlx_transport
        self._brain_transport = brain_transport
        self._omlx_client: httpx.AsyncClient | None = None
        self._brain_client: httpx.AsyncClient | None = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def _ensure_clients(self) -> tuple[httpx.AsyncClient, httpx.AsyncClient]:
        if not self.omlx_root or not self.brain_url:
            raise RuntimeError(
                "Gateway upstream URLs are unconfigured. Set OMLX_BASE_URL (or M5_OMLX_PORT) "
                "and PERSONAL_BRAIN_URL (or M5_PERSONAL_BRAIN_PORT)."
            )
        if self._omlx_client is None:
            self._omlx_client = httpx.AsyncClient(
                base_url=self.omlx_root,
                timeout=httpx.Timeout(300.0, connect=10.0),
                transport=self._omlx_transport,
            )
        if self._brain_client is None:
            self._brain_client = httpx.AsyncClient(
                base_url=self.brain_url,
                timeout=httpx.Timeout(5.0, connect=2.0),
                transport=self._brain_transport,
            )
        return self._omlx_client, self._brain_client

    async def aclose(self) -> None:
        if self._bg_tasks:
            await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)
        if self._omlx_client is not None:
            await self._omlx_client.aclose()
            self._omlx_client = None
        if self._brain_client is not None:
            await self._brain_client.aclose()
            self._brain_client = None

    def _authenticate_and_resolve_user(
        self, headers: dict[str, str], payload_user: str | None = None
    ) -> tuple[bool, str, str]:
        """Validate Bearer token and resolve `(authorized, user_id, user_name)`."""
        auth = headers.get("authorization", "")
        provided = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        keys_map = self._keys_cache.get()
        aliases = self._aliases_cache.get()

        def _apply_alias(raw_uid: str) -> str:
            uid = (raw_uid or self._default_user).strip()
            seen: set[str] = set()
            while uid in aliases and uid not in seen:
                seen.add(uid)
                uid = str(aliases[uid])
            return uid

        if provided and provided in keys_map:
            entry = keys_map[provided]
            if isinstance(entry, str):
                uid = _apply_alias(entry)
                return True, uid, uid
            if isinstance(entry, dict):
                role = str(entry.get("role") or ("admin" if entry.get("is_admin") else "user")).strip().lower()
                if role not in ("user", "identity_proxy", "admin"):
                    log.warning("Rejected gateway token with invalid role %r", role)
                    return False, "", ""
                if role == "identity_proxy":
                    delegated = (
                        headers.get("x-openwebui-user-id")
                        or headers.get("x-user-id")
                        or payload_user
                        or ""
                    ).strip()
                    if not delegated:
                        return False, "", ""
                    canon = _apply_alias(delegated)
                    uname = headers.get("x-user-name") or canon
                    return True, canon, uname
                if role == "admin":
                    raw_uid = (
                        headers.get("x-user-id")
                        or headers.get("x-openwebui-user-id")
                        or payload_user
                        or str(entry.get("user_id") or self._default_user)
                    )
                    canon = _apply_alias(str(raw_uid))
                    uname = headers.get("x-user-name") or str(entry.get("user_name") or canon)
                    return True, canon, uname
                # Scoped `user` credential: strictly bound to server-side user_id; ignores headers & payload.
                uid = str(entry.get("user_id") or "").strip()
                if not uid:
                    return False, "", ""
                canon = _apply_alias(uid)
                uname = str(entry.get("user_name") or canon)
                return True, canon, uname

        if self._allow_no_auth or (self._master_key and provided and hmac.compare_digest(provided, self._master_key)):
            raw_uid = (
                headers.get("x-user-id")
                or headers.get("x-openwebui-user-id")
                or payload_user
                or self._default_user
            )
            canon = _apply_alias(raw_uid)
            uname = headers.get("x-user-name") or canon
            return True, canon, uname

        return False, "", ""

    async def _send_json(self, send: Any, status: int, data: Any) -> None:
        body = json.dumps(data).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def _read_body(self, receive: Any) -> bytes:
        chunks: list[bytes] = []
        while True:
            msg = await receive()
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body", False):
                break
        return b"".join(chunks)

    def _upstream_headers(self, incoming: dict[str, str], *, content_type: str | None = None) -> dict[str, str]:
        out = {
            k: v
            for k, v in incoming.items()
            if k not in _HOP_BY_HOP_REQ_HEADERS and not k.startswith("x-brain-")
        }
        if self._master_key:
            out["authorization"] = f"Bearer {self._master_key}"
        if content_type:
            out["content-type"] = content_type
        return out

    def _brain_headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self._master_key:
            h["Authorization"] = f"Bearer {self._master_key}"
        return h

    async def _fetch_context_block(self, *, user_id: str, user_name: str, query: str) -> str:
        _, brain = self._ensure_clients()
        try:
            resp = await brain.post(
                "/api/v1/context",
                json={
                    "user_id": user_id,
                    "user_name": user_name,
                    "query": query[:1500],
                    "persona": "auto",
                    "limit": 8,
                },
                headers=self._brain_headers(),
                timeout=2.5,
            )
            if resp.status_code == 200:
                return str(resp.json().get("context_block") or "").strip()
        except Exception as exc:
            log.debug("Brain context lookup skipped: %s", exc)
        return ""

    def _schedule_turn_capture(
        self,
        *,
        user_id: str,
        user_text: str,
        assistant_text: str,
        source: str,
        extract_now: bool,
    ) -> None:
        if not user_text.strip() or not assistant_text.strip():
            return

        async def _post() -> None:
            _, brain = self._ensure_clients()
            try:
                await brain.post(
                    "/api/v1/turn",
                    json={
                        "user_id": user_id,
                        "content": f"User: {user_text[:2500]}\nAssistant: {assistant_text[:2500]}",
                        "source": source,
                        "persona": "default",
                        "extract_now": extract_now,
                        "sync": extract_now,
                    },
                    headers=self._brain_headers(),
                    timeout=15.0 if extract_now else 4.0,
                )
            except Exception as exc:
                log.debug("Background turn capture failed: %s", exc)

        task = asyncio.create_task(_post())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    self._ensure_clients()
                    await send({"type": "lifespan.startup.complete"})
                elif msg["type"] == "lifespan.shutdown":
                    await self.aclose()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
            return

        if scope["type"] != "http":
            return

        path = scope.get("path", "")
        method = scope.get("method", "GET").upper()
        qs = scope.get("query_string", b"").decode("latin1")
        target_path = f"{path}?{qs}" if qs else path
        headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])}

        if path == "/health" and method == "GET":
            await self._send_json(
                send,
                200,
                {
                    "status": "ok",
                    "service": "brain-gateway",
                    "upstream_omlx": self.omlx_root,
                    "brain_url": self.brain_url,
                },
            )
            return

        raw_body = await self._read_body(receive) if method in ("POST", "PUT", "PATCH") else b""
        payload: dict[str, Any] | None = None
        if path == "/v1/chat/completions" and method == "POST" and raw_body:
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
                if isinstance(parsed, dict):
                    payload = parsed
            except Exception:
                payload = None

        payload_user = str(payload["user"]) if (payload and payload.get("user")) else None
        if not self._allow_no_auth and not self._master_key and not self._keys_cache.get():
            await self._send_json(
                send,
                503,
                {"error": {"message": "authentication_not_configured", "type": "server_error"}},
            )
            return
        ok, canon_user, user_name = self._authenticate_and_resolve_user(headers, payload_user=payload_user)
        if not ok:
            await self._send_json(
                send,
                401,
                {"error": {"message": "Unauthorized", "type": "invalid_request_error"}},
            )
            return

        if path == "/v1/chat/completions" and method == "POST" and payload is not None:
            await self._handle_chat_completions(
                send=send,
                headers=headers,
                payload=payload,
                canon_user=canon_user,
                user_name=user_name,
            )
            return

        await self._proxy_passthrough(send=send, method=method, target_path=target_path, headers=headers, body=raw_body)

    async def _proxy_passthrough(
        self,
        *,
        send: Any,
        method: str,
        target_path: str,
        headers: dict[str, str],
        body: bytes,
    ) -> None:
        omlx, _ = self._ensure_clients()
        resp = await omlx.request(
            method,
            target_path,
            headers=self._upstream_headers(headers),
            content=body if body else None,
        )
        out_headers = [
            (k.encode("latin1"), v.encode("latin1"))
            for k, v in resp.headers.items()
            if k.lower() not in _HOP_BY_HOP_RESP_HEADERS
        ]
        out_headers.append((b"content-length", str(len(resp.content)).encode()))
        await send({"type": "http.response.start", "status": resp.status_code, "headers": out_headers})
        await send({"type": "http.response.body", "body": resp.content})

    async def _handle_chat_completions(
        self,
        *,
        send: Any,
        headers: dict[str, str],
        payload: dict[str, Any],
        canon_user: str,
        user_name: str,
    ) -> None:
        messages = payload.get("messages")
        if not isinstance(messages, list):
            messages = []

        last_user_text = ""
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                last_user_text = _extract_text(msg.get("content"))
                break

        skip_memory = _should_skip_memory(messages, headers, last_user_text)
        forwarded_payload = dict(payload)
        brain_used = False

        if not skip_memory:
            ctx_block = await self._fetch_context_block(
                user_id=canon_user,
                user_name=user_name,
                query=last_user_text,
            )
            if ctx_block:
                forwarded_payload["messages"] = _inject_context(messages, ctx_block)
                brain_used = True

        stream = bool(forwarded_payload.get("stream", False))
        extract_now = headers.get("x-brain-extract-now", "").strip().lower() in ("1", "true", "yes")
        source = headers.get("x-brain-source", "").strip() or "brain_gateway"
        omlx, _ = self._ensure_clients()
        up_headers = self._upstream_headers(headers, content_type="application/json")
        body_bytes = json.dumps(forwarded_payload).encode("utf-8")

        if not stream:
            resp = await omlx.post("/v1/chat/completions", headers=up_headers, content=body_bytes)
            out_headers = [
                (k.encode("latin1"), v.encode("latin1"))
                for k, v in resp.headers.items()
                if k.lower() not in _HOP_BY_HOP_RESP_HEADERS
            ]
            out_headers.append((b"x-personal-brain-user", canon_user.encode("utf-8")))
            out_headers.append((b"x-personal-brain-injected", b"1" if brain_used else b"0"))
            out_headers.append((b"content-length", str(len(resp.content)).encode()))
            await send({"type": "http.response.start", "status": resp.status_code, "headers": out_headers})
            await send({"type": "http.response.body", "body": resp.content})

            if resp.status_code == 200 and not skip_memory:
                try:
                    data = resp.json()
                    ans = str(data["choices"][0]["message"].get("content") or "")
                    self._schedule_turn_capture(
                        user_id=canon_user,
                        user_text=last_user_text,
                        assistant_text=ans,
                        source=source,
                        extract_now=extract_now,
                    )
                except Exception:
                    pass
            return

        # Streaming SSE path: forward chunks in real time while accumulating assistant delta text
        async with omlx.stream("POST", "/v1/chat/completions", headers=up_headers, content=body_bytes) as resp:
            out_headers = [
                (k.encode("latin1"), v.encode("latin1"))
                for k, v in resp.headers.items()
                if k.lower() not in _HOP_BY_HOP_RESP_HEADERS
            ]
            out_headers.append((b"x-personal-brain-user", canon_user.encode("utf-8")))
            out_headers.append((b"x-personal-brain-injected", b"1" if brain_used else b"0"))
            await send({"type": "http.response.start", "status": resp.status_code, "headers": out_headers})

            sse_buf = ""
            acc_parts: list[str] = []
            async for chunk in resp.aiter_bytes():
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
                if resp.status_code == 200 and not skip_memory:
                    sse_buf += chunk.decode("utf-8", errors="replace")
                    while "\n" in sse_buf:
                        line, sse_buf = sse_buf.split("\n", 1)
                        line = line.strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            ev = json.loads(data_str)
                            delta = ((ev.get("choices") or [{}])[0].get("delta") or {}).get("content")
                            if isinstance(delta, str) and delta:
                                acc_parts.append(delta)
                        except Exception:
                            pass

            await send({"type": "http.response.body", "body": b"", "more_body": False})
            if resp.status_code == 200 and not skip_memory and acc_parts:
                self._schedule_turn_capture(
                    user_id=canon_user,
                    user_text=last_user_text,
                    assistant_text="".join(acc_parts),
                    source=source,
                    extract_now=extract_now,
                )


def create_app() -> BrainGatewayApp:
    if not default_omlx_url() or not default_brain_url():
        raise RuntimeError("Set OMLX_BASE_URL (or M5_OMLX_PORT) and PERSONAL_BRAIN_URL (or M5_PERSONAL_BRAIN_PORT).")
    return BrainGatewayApp()


def main() -> None:
    parser = argparse.ArgumentParser(description="Universal OpenAI-Compatible Brain Gateway")
    parser.add_argument("--host", default="0.0.0.0")
    env_port = os.environ.get("M5_BRAIN_GW_PORT", "").strip()
    parser.add_argument(
        "--port",
        type=int,
        default=int(env_port) if env_port else None,
        help="HTTP listen port (required, or set M5_BRAIN_GW_PORT)",
    )
    parser.add_argument("--no-auth", action="store_true")
    args = parser.parse_args()
    if args.port is None:
        parser.error("Pass --port or set M5_BRAIN_GW_PORT (run deploy/bin/choose_ports.sh first).")
    if not default_omlx_url() or not default_brain_url():
        parser.error("Set OMLX_BASE_URL (or M5_OMLX_PORT) and PERSONAL_BRAIN_URL (or M5_PERSONAL_BRAIN_PORT).")

    import uvicorn

    app = BrainGatewayApp(
        master_api_key="" if args.no_auth else read_api_key(),
        allow_no_auth=bool(args.no_auth),
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
