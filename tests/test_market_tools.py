"""Unit tests for Market Data (yfinance + FRED) tools and local_quick_ask tool loop."""

from __future__ import annotations

import json
from typing import Any

from harness_lab import market_tools, mcp_server
from harness_lab.client import LLMResponse


def test_market_tool_schemas_well_formed() -> None:
    names = [s["function"]["name"] for s in market_tools.MARKET_TOOL_SCHEMAS]
    assert names == ["get_market_snapshot", "get_ticker_quote", "get_fred_macro"]
    for schema in market_tools.MARKET_TOOL_SCHEMAS:
        assert schema["type"] == "function"
        assert "description" in schema["function"]
        assert schema["function"]["parameters"]["type"] == "object"


def test_execute_market_tool_unknown() -> None:
    out = json.loads(market_tools.execute_market_tool("nonexistent_tool", {}))
    assert "error" in out
    assert "Unknown tool" in out["error"]


def test_local_quick_ask_auto_calls_market_tool(monkeypatch: Any) -> None:
    calls_seen: list[dict[str, Any]] = []

    class FakeClient:
        def __init__(self, base_url: str, model: str) -> None:
            self.turn = 0

        def chat(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            **kwargs: Any,
        ) -> LLMResponse:
            self.turn += 1
            calls_seen.append({"turn": self.turn, "tools_count": len(tools or []), "messages": list(messages)})
            if self.turn == 1:
                return LLMResponse(
                    content="",
                    reasoning="",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_market_snapshot",
                                "arguments": "{}",
                            },
                        }
                    ],
                    finish_reason="tool_calls",
                    prompt_tokens=100,
                    completion_tokens=20,
                    cached_tokens=0,
                    reasoning_tokens=0,
                    latency_s=0.1,
                )
            return LLMResponse(
                content="S&P 500 closed at 7066.17 (+0.28%).",
                reasoning="",
                tool_calls=[],
                finish_reason="stop",
                prompt_tokens=200,
                completion_tokens=30,
                cached_tokens=100,
                reasoning_tokens=0,
                latency_s=0.1,
            )

    monkeypatch.setattr(mcp_server, "LocalLLMClient", FakeClient)
    monkeypatch.setattr(mcp_server, "_fetch_brain_context", lambda *a, **kw: "")
    monkeypatch.setattr(
        mcp_server,
        "execute_market_tool",
        lambda name, args: json.dumps({"source": "yfinance + FRED", "snapshot": [{"symbol": "^GSPC", "price": 7066.17}]}),
    )

    res = mcp_server.local_quick_ask("How were the US stock markets today?", use_brain=False)
    assert res["turns"] == 2
    assert res["tools_enabled"] is True
    assert res["tools_called"] == [{"name": "get_market_snapshot", "arguments": {}}]
    assert "7066.17" in res["content"]
    assert calls_seen[0]["tools_count"] == 3


def test_local_quick_ask_disable_tools(monkeypatch: Any) -> None:
    seen_tools: list[Any] = []

    class FakeClient:
        def __init__(self, base_url: str, model: str) -> None:
            pass

        def chat(self, messages: list[dict[str, Any]], tools: Any = None, **kwargs: Any) -> LLMResponse:
            seen_tools.append(tools)
            return LLMResponse(
                content="2 + 2 = 4",
                reasoning="",
                tool_calls=[],
                finish_reason="stop",
                prompt_tokens=50,
                completion_tokens=10,
                cached_tokens=0,
                reasoning_tokens=0,
                latency_s=0.05,
            )

    monkeypatch.setattr(mcp_server, "LocalLLMClient", FakeClient)
    monkeypatch.setattr(mcp_server, "_fetch_brain_context", lambda *a, **kw: "")

    res = mcp_server.local_quick_ask("What is 2+2?", use_brain=False, enable_tools=False)
    assert res["turns"] == 1
    assert res["tools_enabled"] is False
    assert res["tools_called"] == []
    assert seen_tools == [None]
