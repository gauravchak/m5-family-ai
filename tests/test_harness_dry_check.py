import pathlib
import sys
from typing import Any

from harness_lab import harness_v1
from harness_lab.client import LLMResponse
from harness_lab.runner import dry_check_tasks, load_all_tasks
from harness_lab.tools import WorkspaceTools


def test_public_and_research_tasks_dry_check() -> None:
    tasks = load_all_tasks()
    assert len(tasks) >= 12
    assert dry_check_tasks(tasks) == 0


def test_harness_v1_preserves_reasoning_content_by_default(tmp_path: pathlib.Path) -> None:
    (tmp_path / "f.py").write_text("x = 1\n", encoding="utf-8")

    class FakeClient:
        def __init__(self) -> None:
            self.calls = 0
            self.seen: list[list[dict[str, Any]]] = []

        def chat(self, messages: list[dict[str, Any]], tools: Any = None, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            self.seen.append([dict(m) for m in messages])
            if self.calls == 1:
                return LLMResponse(
                    content="editing",
                    reasoning="step 1 thought",
                    tool_calls=[{"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"f.py","content":"x = 2\\n"}'}}],
                    finish_reason="tool_calls",
                    prompt_tokens=80,
                    completion_tokens=15,
                    cached_tokens=0,
                    reasoning_tokens=10,
                    latency_s=0.05,
                )
            if self.calls == 2:
                return LLMResponse(
                    content="verifying",
                    reasoning="step 2 thought",
                    tool_calls=[{"id": "c2", "type": "function", "function": {"name": "run_shell", "arguments": '{"command":"python -c \\"import f; assert f.x == 2\\""}'}}],
                    finish_reason="tool_calls",
                    prompt_tokens=110,
                    completion_tokens=15,
                    cached_tokens=60,
                    reasoning_tokens=8,
                    latency_s=0.05,
                )
            return LLMResponse(
                content="Done!",
                reasoning="final thought",
                tool_calls=[],
                finish_reason="stop",
                prompt_tokens=130,
                completion_tokens=8,
                cached_tokens=90,
                reasoning_tokens=4,
                latency_s=0.05,
            )

    c_default = FakeClient()
    harness_v1.run_agent("Update f.py", WorkspaceTools(tmp_path, python_bin=sys.executable), c_default, max_turns=6)  # type: ignore[arg-type]
    turn2_asst = [m for m in c_default.seen[1] if m["role"] == "assistant"][0]
    assert turn2_asst.get("reasoning_content") == "step 1 thought"

    c_strip = FakeClient()
    harness_v1.run_agent("Update f.py", WorkspaceTools(tmp_path, python_bin=sys.executable), c_strip, max_turns=6, preserve_reasoning=False)  # type: ignore[arg-type]
    turn2_asst_strip = [m for m in c_strip.seen[1] if m["role"] == "assistant"][0]
    assert "reasoning_content" not in turn2_asst_strip
