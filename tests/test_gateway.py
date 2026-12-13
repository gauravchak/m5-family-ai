"""Offline integration tests for Universal Brain Gateway (`:8001`)."""

from __future__ import annotations

import asyncio
import json
import pathlib
from typing import Any

import httpx

from personal_brain.gateway import BrainGatewayApp


def _make_gateway(
    tmp_path: pathlib.Path,
    *,
    brain_down: bool = False,
) -> tuple[BrainGatewayApp, list[dict[str, Any]], list[dict[str, Any]]]:
    recorded_omlx: list[dict[str, Any]] = []
    recorded_brain: list[dict[str, Any]] = []

    keys_file = tmp_path / "gateway_keys.json"
    keys_file.write_text(
        json.dumps(
            {
                "pb-client-alice": {"user_id": "client_user_99", "user_name": "Alice"},
                "pb-child-token": {"user_id": "family_kid", "user_name": "Kid"},
            }
        )
    )
    aliases_file = tmp_path / "user_aliases.json"
    aliases_file.write_text(json.dumps({"client_user_99": "alice", "owui_alice_uuid": "alice"}))

    async def omlx_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer master-secret"
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen4-35b-a3b-oq4e"}]})
        body = json.loads(request.content.decode("utf-8"))
        recorded_omlx.append({"path": request.url.path, "body": body})
        if body.get("stream"):
            sse = (
                'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"Alice!"}}]}\n\n'
                "data: [DONE]\n\n"
            ).encode("utf-8")
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={"id": "cmpl-1", "choices": [{"message": {"role": "assistant", "content": "ACME and GLOBEX"}}]},
        )

    async def brain_handler(request: httpx.Request) -> httpx.Response:
        if brain_down:
            raise httpx.ConnectError("brain offline", request=request)
        body = json.loads(request.content.decode("utf-8"))
        recorded_brain.append({"path": request.url.path, "body": body})
        if request.url.path == "/api/v1/context":
            uid = body["user_id"]
            return httpx.Response(
                200,
                json={
                    "user_id": uid,
                    "persona": "investor",
                    "context_block": f"<personal_intelligence>\nActive user: {uid}\nWatchlist: ACME\n</personal_intelligence>",
                },
            )
        return httpx.Response(202, json={"queued": True})

    app = BrainGatewayApp(
        omlx_base_url="http://127.0.0.1:8000/v1",
        brain_base_url="http://127.0.0.1:8095",
        master_api_key="master-secret",
        keys_path=keys_file,
        aliases_path=aliases_file,
        omlx_transport=httpx.MockTransport(omlx_handler),
        brain_transport=httpx.MockTransport(brain_handler),
    )
    return app, recorded_omlx, recorded_brain


def test_gateway_auth_models_and_nonstream_memory(tmp_path: pathlib.Path) -> None:
    async def run() -> None:
        app, rec_omlx, rec_brain = _make_gateway(tmp_path)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as client:
            assert (await client.get("/health")).status_code == 200
            assert (await client.get("/v1/models")).status_code == 401

            r_models = await client.get("/v1/models", headers={"Authorization": "Bearer pb-client-alice"})
            assert r_models.status_code == 200
            assert r_models.json()["data"][0]["id"] == "qwen4-35b-a3b-oq4e"

            r_chat = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer pb-client-alice"},
                json={
                    "model": "qwen4-35b-a3b-oq4e",
                    "messages": [{"role": "user", "content": "Check my watchlist"}],
                },
            )
            assert r_chat.status_code == 200
            assert r_chat.headers["x-personal-brain-user"] == "alice"
            assert r_chat.headers["x-personal-brain-injected"] == "1"

        await app.aclose()

        assert "<personal_intelligence>" in rec_omlx[0]["body"]["messages"][0]["content"]
        assert "Active user: alice" in rec_omlx[0]["body"]["messages"][0]["content"]
        assert [b["path"] for b in rec_brain] == ["/api/v1/context", "/api/v1/turn"]
        assert rec_brain[1]["body"]["user_id"] == "alice"
        assert "ACME and GLOBEX" in rec_brain[1]["body"]["content"]

    asyncio.run(run())


def test_gateway_streaming_and_family_isolation(tmp_path: pathlib.Path) -> None:
    async def run() -> None:
        app, _, rec_brain = _make_gateway(tmp_path)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as client:
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                headers={"Authorization": "Bearer pb-child-token"},
                json={
                    "model": "qwen4-35b-a3b-oq4e",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Explain fractions"}],
                },
            ) as resp:
                body = (await resp.aread()).decode("utf-8")
                assert resp.status_code == 200
                assert resp.headers["x-personal-brain-user"] == "family_kid"
                assert "Alice!" in body
        await app.aclose()

        assert rec_brain[0]["body"]["user_id"] == "family_kid"
        assert rec_brain[1]["path"] == "/api/v1/turn"
        assert rec_brain[1]["body"]["user_id"] == "family_kid"
        assert "Hello Alice!" in rec_brain[1]["body"]["content"]

    asyncio.run(run())


def test_gateway_loop_guard_task_skip_and_offline_fallback(tmp_path: pathlib.Path) -> None:
    async def run() -> None:
        app, rec_omlx, rec_brain = _make_gateway(tmp_path)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as client:
            # Already injected -> loop guard must not double-inject or log turn
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer master-secret", "X-User-ID": "owui_alice_uuid"},
                json={
                    "model": "qwen4-35b-a3b-oq4e",
                    "messages": [
                        {"role": "system", "content": "<personal_intelligence>already</personal_intelligence>"},
                        {"role": "user", "content": "Hello"},
                    ],
                },
            )
            assert r1.headers["x-personal-brain-user"] == "alice"
            assert r1.headers["x-personal-brain-injected"] == "0"

            # Open WebUI / UI meta title task -> must bypass memory
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer master-secret"},
                json={
                    "model": "qwen4-35b-a3b-oq4e",
                    "messages": [{"role": "user", "content": "### Task:\nGenerate a concise title"}],
                },
            )
            assert r2.headers["x-personal-brain-injected"] == "0"
        await app.aclose()
        assert len(rec_brain) == 0
        assert len(rec_omlx) == 2

        # Offline fallback: if :8095 is unreachable, chat still succeeds cleanly
        app_down, _, _ = _make_gateway(tmp_path, brain_down=True)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_down), base_url="http://gw") as client:
            r3 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer master-secret"},
                json={"model": "qwen4-35b-a3b-oq4e", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert r3.status_code == 200
            assert r3.headers["x-personal-brain-injected"] == "0"
        await app_down.aclose()

    asyncio.run(run())
