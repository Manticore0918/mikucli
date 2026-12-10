from __future__ import annotations

from typing import TYPE_CHECKING

from mikucli.logs import RunLog
from mikucli.memory.prompt_budget import check_prompt, fits_prompt
from mikucli.memory.utilities import messages_text

if TYPE_CHECKING:
    from mikucli.multi_agent import OrchestratorSession


def prepare_session_context(
    session: OrchestratorSession, task_prompt: str, run_log: RunLog, *, trace_id: str, parent_span_id: str
) -> str:
    memory = session.memory
    if not (
        memory.active_entries
        or memory.old_entries
        or memory.summary_entries
        or memory.ledger.records
        or (session.long_term_memory is not None and session.long_term_memory.records)
    ):
        return ""

    if not fits_prompt(memory.messages(include_retrieved=False), [], session.context_soft_cap_tokens):
        staged = memory.stage_entries_to_fit_soft_cap(
            retain_rounds=session.retain_recent_rounds, system_overlay="", tools=[],
            soft_cap_tokens=session.context_soft_cap_tokens,
        )
        if staged:
            check_prompt(memory.messages(include_retrieved=False), [], session.context_window_tokens)
            summary = memory.compress_old_entries(session.context_compressor)
            if summary is not None:
                run_log.add_event("memory_compressed", **summary.metadata)
                if trace_id:
                    session.trace_recorder.add_event(parent_span_id, "memory.compressed", summary.metadata)

    history = memory.messages(
        query=task_prompt if memory.retriever is not None else None,
        context_window_tokens=session.context_window_tokens,
        context_soft_cap_tokens=session.context_soft_cap_tokens,
    )[1:]
    duplicate_facts = {
        f"Session fact: {message['content']}" for message in history if message["role"] == "assistant"
    }
    return messages_text([
        message for message in history
        if message["role"] != "system" or message["content"] not in duplicate_facts
    ])
