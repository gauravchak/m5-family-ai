"""Unified Personal-Brain Server: Dual-Transport MCP + Fast Open WebUI REST + Sleep-Time Dreamer.

Modes:
  1. `--transport stdio`: Stdio MCP server for local Antigravity (`mcp_config.json`).
  2. `--transport http --host 0.0.0.0 --port $M5_PERSONAL_BRAIN_PORT`: Always-on LaunchAgent exposing:
       - `/mcp`             Stateful Streamable HTTP MCP (Bearer auth, for Antigravity/MBA/Claude)
       - `/api/v1/context` Fast hybrid recall for Open WebUI Filter inlet (Bearer auth)
       - `/api/v1/turn`    Async turn ingestion for Open WebUI Filter outlet (Bearer auth)
       - `/api/v1/reflect` Hindsight Reflect reasoning query (Bearer auth)
       - `/api/v1/consolidate` On-demand Sleep-Time consolidation (Bearer auth)
       - `/health`         Health check (no secrets exposed)
     Plus a gentle idle Sleep-Time Dreamer background task (`PERSONAL_BRAIN_DREAM_INTERVAL_S`).
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import dataclasses
import hmac
import json
import logging
import os
import pathlib
import threading
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

from personal_brain.consolidator import MemoryConsolidator
from personal_brain.embeddings import LocalEmbedder, read_api_key
from personal_brain.gateway import DEFAULT_KEYS_PATH, _JsonFileCache
from personal_brain.retriever import HybridRetriever
from personal_brain.store import BrainStore

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("personal_brain.server")

DEFAULT_USER = os.environ.get("PERSONAL_BRAIN_DEFAULT_USER", "default")
DEFAULT_DREAM_INTERVAL_S = int(os.environ.get("PERSONAL_BRAIN_DREAM_INTERVAL_S", "1800"))


@dataclasses.dataclass(frozen=True)
class Principal:
    principal_id: str
    canonical_user_id: str
    role: str = "user"  # "user" | "identity_proxy" | "admin"

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


_CURRENT_PRINCIPAL: contextvars.ContextVar[Principal | None] = contextvars.ContextVar(
    "personal_brain_principal", default=None
)

_store = BrainStore()
_embedder = LocalEmbedder()
_retriever = HybridRetriever(_store, embedder=_embedder)
_consolidator = MemoryConsolidator(_store, embedder=_embedder, retriever=_retriever)

mcp = MCPServer(
    name="personal-brain",
    instructions=(
        "Local Cognitive Memory & Personal Intelligence engine (`SQLite WAL + FTS5 + sqlite-vec + "
        "Bi-Temporal Entity Graph + Sleep-Time Dreamer`). Call `brain_recall` or `brain_profile` before "
        "guessing user preferences, watchlists, expertise level, or prior project context; call `brain_retain` "
        "to store durable facts, decisions, watchlist changes, or preferences across Open WebUI, Antigravity, "
        "and Claude Code."
    ),
)


def _enforce_user_scope(requested_user_id: str | None) -> str:
    """Resolve effective canonical user_id from the authenticated Principal, blocking cross-user access."""
    req = (requested_user_id or "").strip()
    principal = _CURRENT_PRINCIPAL.get()
    if principal is None:
        return _store.resolve_user(req or DEFAULT_USER)
    if principal.is_admin:
        return _store.resolve_user(req or principal.canonical_user_id)
    if principal.role == "identity_proxy":
        if not req:
            raise PermissionError("Delegated proxy credential requires an explicit non-empty user_id.")
        return _store.resolve_user(req)
    # Ordinary scoped `user` token: omitting user_id targets own canonical account; any other user_id fails closed.
    if req:
        resolved_req = _store.resolve_user(req)
        if req not in (principal.principal_id, principal.canonical_user_id) and resolved_req != principal.canonical_user_id:
            raise PermissionError(f"User scope violation: token bound to '{principal.principal_id}'")
    return principal.canonical_user_id


@mcp.tool()
def brain_recall(
    query: str,
    user_id: str = "",
    persona: str = "auto",
    limit: int = 8,
    include_historical: bool = False,
) -> dict[str, Any]:
    """Hybrid 3-signal recall (FTS5 BM25 + Qwen3 vector cosine + 2-hop graph + Mental Models)."""
    eff_user = _enforce_user_scope(user_id)
    return _retriever.recall(
        query,
        user_id=eff_user,
        persona=persona,
        limit=max(1, min(limit, 25)),
        include_historical=include_historical,
    )


@mcp.tool()
def brain_retain(
    content: str,
    user_id: str = "",
    source: str = "mcp",
    persona: str = "default",
    category: str = "auto",
) -> dict[str, Any]:
    """Store an episode and extract bi-temporal facts + entity graph edges immediately."""
    eff_user = _enforce_user_scope(user_id)
    return _consolidator.retain(
        content,
        user_id=eff_user,
        source=source,
        persona=persona,
        category=category,
        extract_now=True,
    )


@mcp.tool()
def brain_profile(user_id: str = "", persona: str = "auto") -> dict[str, Any]:
    """Inspect a user's synthesized Honcho Persona Cards and active high-utility facts."""
    eff_user = _enforce_user_scope(user_id)
    canon = _store.resolve_user(eff_user)
    return {
        "user_id": canon,
        "mental_models": _store.get_mental_models(canon, persona=persona),
        "active_facts": _store.get_active_facts(canon, persona=persona, limit=30),
        "stats": _store.stats(canon),
    }


@mcp.tool()
def brain_reflect(
    question: str,
    user_id: str = "",
    persona: str = "auto",
) -> dict[str, Any]:
    """Hindsight Reflect: reason across Mental Models, active/superseded facts, graph paths, and raw logs."""
    eff_user = _enforce_user_scope(user_id)
    return _consolidator.reflect(question, user_id=eff_user, persona=persona)


@mcp.tool()
def brain_forget_or_supersede(
    fact_id_or_query: str,
    reason: str = "user_requested",
    user_id: str = "",
) -> dict[str, Any]:
    """Close (`valid_to = now`) matching active facts while preserving audit timeline."""
    eff_user = _enforce_user_scope(user_id)
    count = _store.invalidate_fact(user_id=eff_user, fact_id_or_query=fact_id_or_query, reason=reason)
    return {"user_id": _store.resolve_user(eff_user), "invalidated_count": count}


@mcp.tool()
def brain_consolidate(user_id: str = "", sync_flywheel: bool | None = None) -> dict[str, Any]:
    """Run Sleep-Time consolidation (global flywheel ingestion restricted to admin principals)."""
    principal = _CURRENT_PRINCIPAL.get()
    eff_user = _enforce_user_scope(user_id)
    if principal is not None and not principal.is_admin:
        if sync_flywheel:
            raise PermissionError("Global flywheel sync requires admin privileges.")
        do_sync = False
    else:
        do_sync = True if sync_flywheel is None else bool(sync_flywheel)
    fly = _consolidator.sync_flywheel(user_id=eff_user) if do_sync else {"imported": 0}
    dream = _consolidator.dream_consolidate(user_id=eff_user)
    return {"flywheel_sync": fly, "dream": dream}


@mcp.tool()
def brain_status(user_id: str = "") -> dict[str, Any]:
    """Return Personal-Brain statistics strictly scoped to the resolved user."""
    eff_user = _enforce_user_scope(user_id)
    return _store.stats(eff_user)


def _format_context_block(recalled: dict[str, Any], user_name: str = "User") -> str:
    lines = [
        "<personal_intelligence>",
        f"Active user: {user_name} (persona={recalled['persona']})",
    ]
    mm = recalled.get("mental_models") or {}
    if mm:
        lines.append("Mental models (synthesized user understanding):")
        for p, rec in mm.items():
            lines.append(f"- [{p}] {rec['summary']}")
    facts = recalled.get("facts") or []
    if facts:
        lines.append("Relevant active facts:")
        for f in facts[:12]:
            lines.append(f"- [{f['category']}] {f['subject']} {f['relation']} {f['object']}")
    paths = recalled.get("graph_paths") or []
    if paths:
        lines.append("Associative links:")
        for gp in paths[:6]:
            lines.append(f"- {gp['src']} -> {gp['relation']} -> {gp['dst']}")
    eps = recalled.get("episodes") or []
    if eps:
        lines.append("Relevant recent episodes:")
        for ep in eps[:4]:
            lines.append(f"- ({ep['created_at']} | {ep['source']}): {ep['content'][:280]}")
    lines.extend(
        [
            "",
            "Instructions:",
            "1. Match explanation depth and terminology to the user's Mental Model (skip basic intros for experts).",
            "2. If the user references 'my watchlist', 'my stocks', or 'my portfolio', extract their saved tickers from facts above and use any available market-data tool or reply clearly if none is loaded.",
            "3. Prefer newer active facts over older superseded notes; never invent personal facts not grounded above or in the conversation.",
            "</personal_intelligence>",
        ]
    )
    return "\n".join(lines)


async def _sleep_dreamer_loop(stop_event: asyncio.Event) -> None:
    await asyncio.sleep(30)
    while not stop_event.is_set():
        try:
            await asyncio.to_thread(_consolidator.sync_flywheel, user_id=DEFAULT_USER)
            res = await asyncio.to_thread(_consolidator.dream_consolidate)
            if any(v.get("episodes_processed", 0) > 0 for v in (res.get("users") or {}).values()):
                log.info("Sleep-Time Dreamer cycle complete: %s", json.dumps(res))
        except Exception as exc:
            log.warning("Sleep-Time Dreamer error: %s", exc)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=float(DEFAULT_DREAM_INTERVAL_S))
        except asyncio.TimeoutError:
            continue


class _PersonalBrainHTTPApp:
    """ASGI wrapper combining fail-closed principal Bearer auth, Open WebUI fast REST endpoints, and Streamable HTTP MCP."""

    def __init__(
        self,
        mcp_app: Any,
        expected_token: str,
        *,
        allow_no_auth: bool = False,
        keys_path: pathlib.Path | None = DEFAULT_KEYS_PATH,
    ) -> None:
        self._mcp_app = mcp_app
        self._expected = expected_token
        self._allow_no_auth = allow_no_auth
        self._keys_cache = _JsonFileCache(keys_path, fail_closed_on_error=True)
        self._dream_stop = asyncio.Event()
        self._dream_task: asyncio.Task[None] | None = None

    def _authenticate(self, provided: str) -> Principal | None:
        keys_map = self._keys_cache.get()
        if provided and provided in keys_map:
            entry = keys_map[provided]
            if isinstance(entry, str):
                uid = entry.strip()
                return Principal(principal_id=uid, canonical_user_id=_store.resolve_user(uid), role="user") if uid else None
            if isinstance(entry, dict):
                role = str(entry.get("role") or ("admin" if entry.get("is_admin") else "user")).strip().lower()
                if role not in ("user", "identity_proxy", "admin"):
                    return None
                uid = str(entry.get("user_id") or "").strip()
                if role == "identity_proxy":
                    return Principal(principal_id=uid or "identity_proxy", canonical_user_id="", role="identity_proxy")
                if not uid and role == "user":
                    return None
                eff_uid = uid or DEFAULT_USER
                return Principal(principal_id=eff_uid, canonical_user_id=_store.resolve_user(eff_uid), role=role)
        if self._allow_no_auth:
            return Principal(principal_id=DEFAULT_USER, canonical_user_id=_store.resolve_user(DEFAULT_USER), role="admin")
        if self._expected and provided and hmac.compare_digest(provided, self._expected):
            return Principal(principal_id=DEFAULT_USER, canonical_user_id=_store.resolve_user(DEFAULT_USER), role="admin")
        return None

    async def _send_json(self, send: Any, status: int, data: Any, extra_headers: list[tuple[bytes, bytes]] | None = None) -> None:
        body = json.dumps(data).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            *(extra_headers or []),
        ]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    async def _read_json(self, receive: Any) -> dict[str, Any]:
        chunks: list[bytes] = []
        while True:
            msg = await receive()
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body", False):
                break
        raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
        return json.loads(raw) if raw else {}

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "lifespan":
            async def wrapped_receive():
                return await receive()

            async def wrapped_send(msg: dict[str, Any]):
                if msg.get("type") == "lifespan.startup.complete":
                    if DEFAULT_DREAM_INTERVAL_S > 0:
                        self._dream_task = asyncio.create_task(_sleep_dreamer_loop(self._dream_stop))
                elif msg.get("type") == "lifespan.shutdown.complete":
                    self._dream_stop.set()
                    if self._dream_task is not None:
                        self._dream_task.cancel()
                await send(msg)

            await self._mcp_app(scope, wrapped_receive, wrapped_send)
            return

        if scope["type"] != "http":
            await self._mcp_app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "GET").upper()

        if path == "/health":
            await self._send_json(send, 200, {"status": "ok", "service": "personal-brain"})
            return

        if path.startswith("/.well-known/"):
            await self._send_json(send, 404, {"error": "not_found"})
            return

        if not self._allow_no_auth and not self._expected and not self._keys_cache.get():
            await self._send_json(send, 503, {"error": "authentication_not_configured"})
            return

        headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])}
        auth = headers.get("authorization", "")
        provided = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        principal = self._authenticate(provided)
        if principal is None:
            await self._send_json(
                send,
                401,
                {"error": "unauthorized"},
                extra_headers=[(b"www-authenticate", b"Bearer")],
            )
            return

        tok = _CURRENT_PRINCIPAL.set(principal)
        try:
            await self._handle_authed(path, method, principal, receive, send, scope)
        finally:
            _CURRENT_PRINCIPAL.reset(tok)

    async def _handle_authed(
        self,
        path: str,
        method: str,
        principal: Principal,
        receive: Any,
        send: Any,
        scope: dict[str, Any],
    ) -> None:
        if path == "/api/v1/context" and method == "POST":
            payload = await self._read_json(receive)
            try:
                uid = _enforce_user_scope(payload.get("user_id"))
            except PermissionError as exc:
                await self._send_json(send, 403, {"error": str(exc)})
                return
            uname = str(payload.get("user_name") or "User")
            query = str(payload.get("query") or "")
            persona = str(payload.get("persona") or "auto")
            limit = int(payload.get("limit") or 8)
            recalled = await asyncio.to_thread(
                _retriever.recall, query, user_id=uid, persona=persona, limit=limit
            )
            recalled["context_block"] = _format_context_block(recalled, user_name=uname)
            await self._send_json(send, 200, recalled)
            return

        if path == "/api/v1/turn" and method == "POST":
            payload = await self._read_json(receive)
            try:
                uid = _enforce_user_scope(payload.get("user_id"))
            except PermissionError as exc:
                await self._send_json(send, 403, {"error": str(exc)})
                return
            content = str(payload.get("content") or "")
            source = str(payload.get("source") or "openwebui")
            persona = str(payload.get("persona") or "default")
            extract_now = bool(payload.get("extract_now", False))
            if not content.strip():
                await self._send_json(send, 200, {"skipped": True})
                return

            def _bg_retain() -> None:
                try:
                    _consolidator.retain(
                        content,
                        user_id=uid,
                        source=source,
                        persona=persona,
                        extract_now=extract_now,
                    )
                except Exception as exc:
                    log.warning("Background turn retain failed: %s", exc)

            if payload.get("sync"):
                res = await asyncio.to_thread(
                    _consolidator.retain, content, user_id=uid, source=source, persona=persona, extract_now=extract_now
                )
                await self._send_json(send, 200, res)
            else:
                threading.Thread(target=_bg_retain, daemon=True).start()
                await self._send_json(send, 202, {"queued": True, "user_id": _store.resolve_user(uid)})
            return

        if path == "/api/v1/reflect" and method == "POST":
            payload = await self._read_json(receive)
            try:
                uid = _enforce_user_scope(payload.get("user_id"))
            except PermissionError as exc:
                await self._send_json(send, 403, {"error": str(exc)})
                return
            res = await asyncio.to_thread(
                _consolidator.reflect,
                str(payload.get("question") or ""),
                user_id=uid,
                persona=str(payload.get("persona") or "auto"),
            )
            await self._send_json(send, 200, res)
            return

        if path == "/api/v1/consolidate" and method == "POST":
            payload = await self._read_json(receive)
            req_uid = payload.get("user_id")
            if principal.is_admin:
                target_uid = str(req_uid) if req_uid else None
            elif principal.role == "identity_proxy":
                await self._send_json(send, 403, {"error": "Proxy credentials cannot trigger consolidation"})
                return
            else:
                try:
                    target_uid = _enforce_user_scope(str(req_uid) if req_uid else None)
                except PermissionError as exc:
                    await self._send_json(send, 403, {"error": str(exc)})
                    return
            res = await asyncio.to_thread(
                _consolidator.dream_consolidate,
                user_id=target_uid,
            )
            await self._send_json(send, 200, res)
            return

        if path == "/api/v1/stats" and method == "GET":
            if principal.is_admin:
                await self._send_json(send, 200, _store.stats())
            elif principal.role == "identity_proxy":
                await self._send_json(send, 403, {"error": "Proxy credentials cannot read stats"})
            else:
                await self._send_json(send, 200, _store.stats(principal.canonical_user_id))
            return

        await self._mcp_app(scope, receive, send)


def main() -> None:
    parser = argparse.ArgumentParser(description="Personal-Brain MCP & REST Server")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="0.0.0.0")
    env_port = os.environ.get("M5_PERSONAL_BRAIN_PORT", "").strip()
    parser.add_argument(
        "--port",
        type=int,
        default=int(env_port) if env_port else None,
        help="HTTP listen port (required for --transport http; or set M5_PERSONAL_BRAIN_PORT)",
    )
    parser.add_argument("--no-auth", action="store_true")
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        if args.port is None:
            parser.error("HTTP transport requires --port or M5_PERSONAL_BRAIN_PORT (run deploy/bin/choose_ports.sh first).")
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
        token = "" if args.no_auth else read_api_key()
        wrapped = _PersonalBrainHTTPApp(
            starlette_app,
            expected_token=token,
            allow_no_auth=bool(args.no_auth),
        )
        uvicorn.run(wrapped, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
