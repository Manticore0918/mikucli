from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from mikucli.langgraph_runtime import GraphAgentSession
from mikucli.llm import AssistantMessage, TokenUsage, ToolCall
from mikucli.memory import LongTermMemory, MemoryEntry, MemoryRetriever, MemoryType
from mikucli.memory.prompt_budget import fits_prompt
from mikucli.observability.recorder import LocalTraceRecorder
from mikucli.observability.store import LocalTraceStore
from mikucli.react import AgentSession
from mikucli.skills import Skill, SkillScope
from mikucli.tools import ToolRegistry
from mikucli.workspace import Workspace


class FakeClient:
    def __init__(self, responses: list[AssistantMessage]) -> None:
        self.responses = responses
        self.requests: list[list[dict[str, Any]]] = []

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        stream: bool = False,
    ) -> AssistantMessage:
        self.requests.append(messages)
        response = self.responses.pop(0)
        return response(messages) if callable(response) else response


def _compression_response(messages):
    parts = json.loads(messages[-1]["content"].split("\n\n", 1)[1])
    source = next(part for part in parts if "User prefers concise answers." in part["text"])
    return AssistantMessage(content=json.dumps({"summary": "compressed old context",
        "covered_parts": [part["part_id"] for part in parts], "records": [], "durable_facts": [
            {"source_id": source["source_id"], "quote": "User prefers concise answers.", "scope": "workspace"}
        ]}), tool_calls=[], raw={}, token_usage=TokenUsage(total_tokens=10))


class FakeConsole:
    def __init__(self) -> None:
        self.progress_messages: list[str] = []

    def progress(self, message: str) -> None:
        self.progress_messages.append(message)

    def tool_request(self, name: str, arguments: dict[str, Any]) -> None:
        pass

    def tool_result(self, name: str, ok: bool, content: str, diff: str = "") -> None:
        pass

    def answer(self, content: str) -> None:
        pass

    def token_usage(self, usage: TokenUsage) -> None:
        pass


class FakeEmbeddingClient:
    model = "test-embedding"

    def embed(self, inputs: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in inputs]


class AgentSessionMemoryTests(unittest.TestCase):
    def test_single_turn_preflight_compresses_until_tool_loop_fits_soft_cap(self) -> None:
        for runtime in (AgentSession, GraphAgentSession):
            with self.subTest(runtime=runtime.__name__), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                responses = []
                for name in ("first", "second"):
                    (root / name).write_text("x" * 2000, encoding="utf-8")
                    call = ToolCall(id=name, name="read_file", arguments={"path": name})
                    responses.append(AssistantMessage("", [call], {}, TokenUsage(total_tokens=1)))
                client = FakeClient([
                    *responses, _compression_response, AssistantMessage("done", [], {}, TokenUsage(total_tokens=1))
                ])
                session = runtime(
                    client=client, model="test", workspace=root, tools=ToolRegistry(Workspace(root)),
                    console=FakeConsole(), system_prompt="test", context_window_tokens=24000,
                    context_soft_cap_tokens=8500, memory_retriever=MemoryRetriever(
                        embedding_client=FakeEmbeddingClient(), embedding_model="test-embedding",
                    ),
                )

                result = session.run_turn("Read both files. User prefers concise answers.")

                self.assertEqual(result.final_answer, "done")
                summary, = session.memory.summary_entries
                self.assertEqual(summary.metadata["source_entry_count"], 3)
                prompt = client.requests[-1]
                self.assertTrue(fits_prompt(prompt, session.model_tools.schemas(), session.context_soft_cap_tokens))
                self.assertEqual([msg["role"] for msg in prompt if msg["role"] != "system"], ["assistant", "tool"])
                self.assertEqual(prompt[-2]["tool_calls"][0]["id"], "second")
                self.assertEqual(prompt[-1]["tool_call_id"], "second")

    def test_oversized_only_batch_stops_before_compression_or_chat(self) -> None:
        for retain_rounds in (0, 3):
            with self.subTest(retain_rounds=retain_rounds), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                client = FakeClient([])
                session = AgentSession(
                    client=client, model="test", workspace=root, tools=ToolRegistry(Workspace(root)),
                    console=FakeConsole(), system_prompt="test", context_window_tokens=8000,
                    retain_recent_rounds=retain_rounds,
                )
                result = session.run_turn("x" * 2200)
                self.assertEqual(result.reason, "context_window_exceeded")
                self.assertEqual(client.requests, [])
                self.assertEqual(len(session.memory.active_entries), 1)

    def test_stop_request_prevents_the_next_model_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            client = FakeClient([])
            session = AgentSession(
                client=client,  # type: ignore[arg-type]
                model="test-model",
                workspace=root,
                tools=ToolRegistry(Workspace(root)),
                console=FakeConsole(),
            )

            result = session.run_turn("long task", stop_requested=lambda: True)

            self.assertEqual(result.final_answer, "Stopped by user.")
            self.assertEqual(client.requests, [])

    def test_active_skill_is_ephemeral_and_recorded_in_run_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace_store = LocalTraceStore(root / ".mikucli" / "observability")
            client = FakeClient(
                [
                    AssistantMessage(content="first done", tool_calls=[], raw={}, token_usage=TokenUsage(total_tokens=1)),
                    AssistantMessage(content="second done", tool_calls=[], raw={}, token_usage=TokenUsage(total_tokens=1)),
                ]
            )
            session = AgentSession(
                client=client,  # type: ignore[arg-type]
                model="test-model",
                workspace=root,
                tools=ToolRegistry(Workspace(root)),
                console=FakeConsole(),
                trace_recorder=LocalTraceRecorder(trace_store, stale_after_seconds=None),
            )
            skill = Skill(
                name="review",
                description="Review code.",
                instructions="Use the active review workflow.",
                scope=SkillScope.WORKSPACE,
                path=root / ".mikucli" / "skills" / "review" / "SKILL.md",
                content_hash="a" * 64,
                metadata={"name": "review", "description": "Review code."},
            )

            first = session.run_turn("inspect auth", active_skill=skill)
            payload = json.loads(first.log_path.read_text(encoding="utf-8"))
            session.run_turn("follow up")

            self.assertIn("Active Skill: $review", client.requests[0][0]["content"])
            self.assertIn("Use the active review workflow.", client.requests[0][0]["content"])
            self.assertNotIn("Active Skill: $review", client.requests[1][0]["content"])
            self.assertEqual(payload["task_prompt"], "inspect auth")
            self.assertEqual(
                payload["metadata"]["skill"],
                {"name": "review", "scope": "workspace", "content_hash": "a" * 64},
            )
            trace = trace_store.fetch_one(
                "select attributes_json from traces where trace_id = ?",
                (payload["metadata"]["trace_id"],),
            )
            self.assertIsNotNone(trace)
            trace_attributes = json.loads(trace["attributes_json"] if trace is not None else "{}")
            self.assertEqual(trace_attributes["skill.name"], "review")
            self.assertEqual(trace_attributes["skill.scope"], "workspace")
            self.assertEqual(trace_attributes["skill.content_hash"], "a" * 64)

    def test_compresses_old_memory_when_token_usage_exceeds_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text("hello", encoding="utf-8")
            console = FakeConsole()
            client = FakeClient(
                [
                    AssistantMessage(
                        content="",
                        tool_calls=[ToolCall(id="call_1", name="list_files", arguments={})],
                        raw={},
                        token_usage=TokenUsage(total_tokens=50),
                    ),
                    AssistantMessage(
                        content="done",
                        tool_calls=[],
                        raw={},
                        token_usage=TokenUsage(total_tokens=32001),
                    ),
                    lambda messages: _compression_response(messages),
                ]
            )
            workspace = Workspace(root)
            long_term_memory = LongTermMemory(root / ".mikucli" / "long_term_memory.json")
            session = AgentSession(
                client=client,  # type: ignore[arg-type]
                model="test-model",
                workspace=root,
                tools=ToolRegistry(workspace),
                console=console,
                context_window_tokens=40000,
                memory_window_entries=1,
                long_term_memory=long_term_memory,
                memory_retriever=MemoryRetriever(
                    embedding_client=FakeEmbeddingClient(),
                    embedding_model="test-embedding",
                ),
                retain_recent_rounds=0,
            )
            session.memory.old_entries.append(
                MemoryEntry(
                    type=MemoryType.CONVERSATION,
                    messages=[{"role": "user", "content": "User prefers concise answers."}],
                    content="User prefers concise answers.",
                )
            )

            result = session.run_turn("list files")

            self.assertEqual(result.final_answer, "done")
            self.assertEqual(session.memory.old_entries, [])
            self.assertEqual(len(session.memory.summary_entries), 1)
            self.assertTrue(any("Compressed" in message for message in console.progress_messages))
            self.assertIn("Session memory summary", session.memory.summary_entries[0].messages[0]["content"])
            self.assertEqual([record.content for record in long_term_memory.records], ["User prefers concise answers."])

    def test_default_soft_cap_and_hard_cap_compress_above_80_percent_of_soft_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text("hello", encoding="utf-8")
            console = FakeConsole()
            client = FakeClient(
                [
                    AssistantMessage(
                        content="",
                        tool_calls=[ToolCall(id="call_1", name="list_files", arguments={})],
                        raw={},
                        # Exactly 80% of 450,000 softcap: should not compress yet.
                        token_usage=TokenUsage(total_tokens=360000),
                    ),
                    AssistantMessage(
                        content="done",
                        tool_calls=[],
                        raw={},
                        # Exceeds 80% of 450,000 softcap while far below 1,000,000 hardcap: auto-compresses.
                        token_usage=TokenUsage(total_tokens=360001),
                    ),
                    lambda messages: _compression_response(messages),
                ]
            )
            workspace = Workspace(root)
            long_term_memory = LongTermMemory(root / ".mikucli" / "long_term_memory.json")
            session = AgentSession(
                client=client,  # type: ignore[arg-type]
                model="test-model",
                workspace=root,
                tools=ToolRegistry(workspace),
                console=console,
                memory_window_entries=1,
                long_term_memory=long_term_memory,
                memory_retriever=MemoryRetriever(
                    embedding_client=FakeEmbeddingClient(),
                    embedding_model="test-embedding",
                ),
                retain_recent_rounds=0,
            )
            self.assertEqual(session.context_window_tokens, 1000000)
            self.assertEqual(session.context_soft_cap_tokens, 450000)
            session.memory.old_entries.append(
                MemoryEntry(
                    type=MemoryType.CONVERSATION,
                    messages=[{"role": "user", "content": "User prefers concise answers."}],
                    content="User prefers concise answers.",
                )
            )

            result = session.run_turn("list files")

            self.assertEqual(result.final_answer, "done")
            # 2 main calls + 1 compression call (only triggered on the second response > 360000).
            self.assertEqual(len(client.requests), 3)
            self.assertEqual(session.memory.old_entries, [])
            self.assertEqual(len(session.memory.summary_entries), 1)
            self.assertEqual([record.content for record in long_term_memory.records], ["User prefers concise answers."])


if __name__ == "__main__":
    unittest.main()
