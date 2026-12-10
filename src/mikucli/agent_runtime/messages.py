from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any

from mikucli.llm import TokenUsage, ToolCall
from mikucli.logs import RunLog
from mikucli.memory import token_usage_ratio
from mikucli.memory.prompt_budget import check_prompt, estimate_prompt_tokens, fits_prompt
from mikucli.skills import Skill

if TYPE_CHECKING:
    from mikucli.react import AgentSession


def assistant_message(content: str, tool_calls: list[ToolCall]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
            }
            for call in tool_calls
        ],
    }


def capture_tool_output(content: str, *, limit: int = 500) -> str:
    mode = os.environ.get("MIKUCLI_OBS_CAPTURE_TOOL_OUTPUT", "summary").strip().casefold()
    if mode == "off":
        return ""
    if mode == "full" or len(content) <= limit:
        return content
    return content[:limit].rstrip() + "\n... truncated ..."


def summarize_value(value: Any, *, limit: int = 500) -> Any:
    if isinstance(value, dict):
        return {str(key): summarize_value(item, limit=limit) for key, item in value.items()}
    if isinstance(value, list):
        return [summarize_value(item, limit=limit) for item in value]
    if isinstance(value, tuple):
        return [summarize_value(item, limit=limit) for item in value]
    if isinstance(value, str):
        if len(value) <= limit:
            return value
        return value[:limit].rstrip() + "\n... truncated ..."
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)


def prepare_model_messages(
    session: AgentSession,
    query: str | None,
    active_skill: Skill | None,
    tool_schemas: list[dict],
    run_log: RunLog,
    trace_id: str,
    parent_span_id: str,
) -> list[dict]:
    overlay = active_skill.system_overlay() if active_skill is not None else ""
    required = session.memory.messages(system_overlay=overlay, include_retrieved=False)
    ledger = session.memory.ledger.message()
    check_prompt([required[0], *([ledger] if ledger else [])], tool_schemas, session.context_window_tokens)
    if not fits_prompt(required, tool_schemas, session.context_soft_cap_tokens):
        staged = session.memory.stage_entries_to_fit_soft_cap(
            retain_rounds=session.retain_recent_rounds, system_overlay=overlay,
            tools=tool_schemas, soft_cap_tokens=session.context_soft_cap_tokens,
        )
        if staged:
            remaining = session.memory.messages(system_overlay=overlay, include_retrieved=False)
            check_prompt(remaining, tool_schemas, session.context_window_tokens)
            usage = TokenUsage(total_tokens=estimate_prompt_tokens(required, tool_schemas))
            session._maybe_compress_context(
                usage, run_log, trace_id=trace_id, parent_span_id=parent_span_id, force=True
            )
    return session.memory.messages(
        query=query,
        system_overlay=overlay,
        context_window_tokens=session.context_window_tokens,
        context_soft_cap_tokens=session.context_soft_cap_tokens,
        tools=tool_schemas,
    )


def maybe_compress_context(
    session: AgentSession,
    usage: TokenUsage,
    run_log: RunLog,
    *,
    trace_id: str,
    parent_span_id: str,
    force: bool,
) -> None:
    ratio = token_usage_ratio(usage.total_tokens, session.context_soft_cap_tokens)
    if ratio is None or (not force and ratio <= session.compression_threshold):
        return
    span_id = session.trace_recorder.start_span(
        trace_id=trace_id,
        name="memory.compress",
        kind="memory",
        parent_span_id=parent_span_id,
        attributes={
            "memory.token_usage_ratio": ratio,
            "llm.total_tokens": usage.total_tokens,
            "context_window_tokens": session.context_window_tokens,
            "context_soft_cap_tokens": session.context_soft_cap_tokens,
        },
    )
    status = "ok"
    span_attributes: dict[str, Any] = {}
    try:
        if not force:
            session.memory.prepare_entries_for_compression(session.retain_recent_rounds)
        session._compress_context(usage, run_log, ratio, span_attributes)
    except BaseException as exc:
        status = "error"
        span_attributes.update({"error.type": type(exc).__name__, "error.message": str(exc)})
        raise
    finally:
        session.trace_recorder.end_span(span_id, status=status, attributes=span_attributes)
