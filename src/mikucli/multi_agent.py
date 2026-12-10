from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from threading import Lock
from typing import Any

from .agent_runtime.cancellation import (
    StopRequested,
    binds_stop_context,
    raise_if_stop_requested,
)
from .agent_runtime.outcomes import finish_session, trace_outcome
from .config import (
    DEFAULT_CONTEXT_WINDOW_TOKENS,
    DEFAULT_MAX_TOOL_INLINE_BYTES,
    resolve_context_soft_cap,
)
from .llm import ModelClient
from .logs import RunLog, RunLogWriter, new_session_id
from .memory import LongTermMemory, MapReduceContextCompressor, MemoryRetriever, SessionMemory
from .memory.archive import SessionArchive
from .memory.prompt_budget import check_prompt, fits_prompt, output_reserve
from .memory.tool_spill import validate_tool_inline_bytes
from .memory.utilities import messages_text
from .observability import TraceRecorder, create_trace_recorder
from .orchestration import (
    DEFAULT_SUBAGENTS,
    ExecutionStep,
    PlanCoordinator,
    PrefixedConsole,
    ReadOnlyTools,
    ReviewDecision,
    SerializedMutationTools,
    StepExecutor,
    StepStatus,
    SubAgentSpec,
    orchestrator_system_prompt,
    parse_execution_plan,
    parse_review_decision,
    subagent_system_prompt,
    summarize_execution,
)
from .orchestration.prompts import prior_session_context_block
from .react import AgentSession, Console, SessionResult, ToolSet
from .run_control import RunLimits, managed_turn
from .skills import Skill


class OrchestratorSession:
    """Plan a task and coordinate SubAgent execution through focused services."""

    def __init__(
        self,
        *,
        client: ModelClient,
        model: str,
        workspace: Path,
        tools: ToolSet,
        console: Console,
        max_steps: int = 30,
        context_window_tokens: int = DEFAULT_CONTEXT_WINDOW_TOKENS,
        context_soft_cap_tokens: int | None = None,
        max_tool_inline_bytes: int = DEFAULT_MAX_TOOL_INLINE_BYTES,
        memory_window_entries: int = 40,
        compression_threshold: float = 0.8,
        long_term_memory: LongTermMemory | None = None,
        memory_retriever: MemoryRetriever | None = None,
        retain_recent_rounds: int = 3,
        subagents: tuple[SubAgentSpec, ...] = DEFAULT_SUBAGENTS,
        max_step_attempts: int = 2,
        trace_recorder: TraceRecorder | None = None,
        run_limits: RunLimits | None = None,
    ) -> None:
        if max_step_attempts <= 0:
            raise ValueError("max_step_attempts must be positive")
        self.model = model
        self.context_window_tokens = context_window_tokens
        self.context_soft_cap_tokens = resolve_context_soft_cap(
            context_window_tokens, context_soft_cap_tokens
        )
        self.compression_threshold = compression_threshold
        self.retain_recent_rounds = retain_recent_rounds
        self.long_term_memory = long_term_memory
        self.context_compressor = MapReduceContextCompressor(
            client=client,
            model=model,
            long_term_memory=long_term_memory,
            chunk_chars=min(6000, max(256, (context_window_tokens - output_reserve(context_window_tokens) - 2500) // 2)),
        )
        self.max_tool_inline_bytes = validate_tool_inline_bytes(max_tool_inline_bytes)
        self.run_limits = run_limits or RunLimits()
        self.workspace = workspace
        self.console = console
        self.subagent_specs = subagents
        self.max_step_attempts = max_step_attempts
        self.trace_recorder = trace_recorder or create_trace_recorder(workspace)
        self.log_writer = RunLogWriter(workspace)
        self._reviewer_lock = Lock()
        self._run_log_lock = Lock()
        self._current_step_by_id: dict[str, ExecutionStep] = {}
        self._plan_coordinator = PlanCoordinator(self)
        self._step_executor = StepExecutor(self)
        self.team_tools = SerializedMutationTools(tools)
        self.memory = SessionMemory(
            system_message={"role": "system", "content": orchestrator_system_prompt(subagents)},
            max_active_entries=memory_window_entries,
            long_term_memory=long_term_memory,
            retriever=memory_retriever,
            archive=SessionArchive(workspace / ".mikucli" / "session_memory.sqlite3"),
        )
        self.subagents = {
            spec.id: AgentSession(
                client=client,
                model=model,
                workspace=workspace,
                tools=self.team_tools if spec.role == "worker" else ReadOnlyTools(self.team_tools),
                console=PrefixedConsole(console, spec.id),
                max_steps=max_steps,
                context_window_tokens=context_window_tokens,
                context_soft_cap_tokens=self.context_soft_cap_tokens,
                max_tool_inline_bytes=self.max_tool_inline_bytes,
                memory_window_entries=memory_window_entries,
                compression_threshold=compression_threshold,
                long_term_memory=long_term_memory,
                memory_retriever=memory_retriever,
                retain_recent_rounds=retain_recent_rounds,
                system_prompt=subagent_system_prompt(spec),
                agent_name=spec.id,
                trace_recorder=self.trace_recorder,
            )
            for spec in subagents
        }

    def clear_chat_history(self) -> None:
        self.memory.clear()
        for agent in self.subagents.values():
            agent.clear_chat_history()
        self.team_tools.reset_denied_calls()

    def request_stop(self) -> None:
        stop = getattr(self.team_tools, "stop_current_process", None)
        if callable(stop):
            stop()

    @managed_turn
    @binds_stop_context
    def run_turn(
        self,
        task_prompt: str,
        *,
        active_skill: Skill | None = None,
        stop_requested: Callable[[], bool] | None = None,
    ) -> SessionResult:
        self.team_tools.reset_denied_calls()
        run_log = RunLog(
            session_id=new_session_id(),
            task_prompt=task_prompt,
            model=self.model,
            workspace=str(self.workspace),
        )
        run_log.metadata["memory_scope_id"] = self.memory.scope_id
        skill_attributes = active_skill.telemetry_attributes() if active_skill is not None else {}
        if active_skill is not None:
            run_log.metadata["skill"] = active_skill.log_metadata()
        trace_id = self.trace_recorder.start_trace(
            run_id=run_log.session_id,
            task_prompt=task_prompt,
            workspace=str(self.workspace),
            model=self.model,
            session_mode="multi_agent",
            attributes={"agent.name": "orchestrator", **skill_attributes},
        )
        if trace_id:
            run_log.metadata["trace_id"] = trace_id
        agent_span_id = self.trace_recorder.start_span(
            trace_id=trace_id,
            name="agent.session",
            kind="agent",
            attributes={
                "agent.name": "orchestrator",
                "model": self.model,
                "workspace": str(self.workspace),
                **skill_attributes,
            },
        )
        workflow_span_id = self.trace_recorder.start_span(
            trace_id=trace_id,
            name="orchestrator.workflow",
            kind="orchestrator",
            parent_span_id=agent_span_id,
            attributes={"agent.name": "orchestrator", **skill_attributes},
        )
        final_answer = ""
        trace_status = "ok"
        trace_attributes: dict[str, Any] = {}
        try:
            run_log.add_event("agent_started", agent="orchestrator")
            raise_if_stop_requested(stop_requested)
            session_context = self._prepare_session_context(
                task_prompt, run_log, trace_id=trace_id, parent_span_id=workflow_span_id
            )
            self.memory.add_conversation({"role": "user", "content": task_prompt}, content=task_prompt)
            try:
                planning = self._plan_coordinator.create_plan(
                    task_prompt,
                    run_log,
                    session_context=session_context,
                    active_skill=active_skill,
                    trace_id=trace_id,
                    workflow_span_id=workflow_span_id,
                    stop_requested=stop_requested,
                )
                steps = planning.steps
                final_answer = planning.direct_answer
                if steps is not None:
                    self._show_plan(steps)
                    self.console.progress("phase 2: executing")
                    self._execute_steps(
                        task_prompt,
                        steps,
                        run_log,
                        session_context=session_context,
                        active_skill=active_skill,
                        trace_id=trace_id,
                        workflow_span_id=workflow_span_id,
                        stop_requested=stop_requested,
                    )
                    raise_if_stop_requested(stop_requested)
                    final_answer = summarize_execution(steps)
                    if any(step.status != "passed" for step in steps):
                        trace_status = "error"
            except ValueError as exc:
                trace_status = "error"
                trace_attributes.update({"error.type": type(exc).__name__, "error.message": str(exc)})
                final_answer = f"Could not execute the orchestrator workflow: {exc}"
                run_log.add_event("workflow_failed", error=str(exc))

            self.memory.add_fact(final_answer)
            self.memory.add_conversation({"role": "assistant", "content": final_answer}, content=final_answer)
            self.console.answer(final_answer)
            run_log.final_answer = final_answer
            return finish_session(self, run_log, final_answer, trace_status)
        except (StopRequested, KeyboardInterrupt):
            trace_status = "stopped"
            final_answer = "Stopped by user."
            run_log.add_event("agent_stopped", reason="user_request")
            self.memory.add_conversation({"role": "assistant", "content": final_answer}, content=final_answer)
            self.console.answer(final_answer)
            run_log.final_answer = final_answer
            return finish_session(self, run_log, final_answer, trace_status)
        except Exception as exc:
            trace_status = "error"
            trace_attributes.update({"error.type": type(exc).__name__, "error.message": str(exc)})
            final_answer = f"Task failed: {exc}"
            self.console.answer(final_answer)
            return finish_session(self, run_log, final_answer, trace_status, exc)
        except BaseException as exc:
            trace_status = "error"
            trace_attributes.update({"error.type": type(exc).__name__, "error.message": str(exc)})
            raise
        finally:
            trace_attributes["final_answer.length"] = len(final_answer)
            trace_attributes["changed_paths"] = list(run_log.changed_paths)
            trace_status = trace_outcome(run_log, trace_status, trace_attributes)
            self.trace_recorder.end_span(workflow_span_id, status=trace_status, attributes=trace_attributes)
            self.trace_recorder.end_span(agent_span_id, status=trace_status, attributes=trace_attributes)
            self.trace_recorder.end_trace(trace_id, status=trace_status, attributes=trace_attributes)

    def _prepare_session_context(
        self, task_prompt: str, run_log: RunLog, *, trace_id: str = "", parent_span_id: str = ""
    ) -> str:
        memory = self.memory
        if not (
            memory.active_entries
            or memory.old_entries
            or memory.summary_entries
            or memory.ledger.records
            or (self.long_term_memory is not None and self.long_term_memory.records)
        ):
            return ""

        if not fits_prompt(memory.messages(include_retrieved=False), [], self.context_soft_cap_tokens):
            staged = memory.stage_entries_to_fit_soft_cap(
                retain_rounds=self.retain_recent_rounds, system_overlay="", tools=[],
                soft_cap_tokens=self.context_soft_cap_tokens,
            )
            if staged:
                check_prompt(memory.messages(include_retrieved=False), [], self.context_window_tokens)
                summary = memory.compress_old_entries(self.context_compressor)
                if summary is not None:
                    run_log.add_event("memory_compressed", **summary.metadata)
                    if trace_id:
                        self.trace_recorder.add_event(parent_span_id, "memory.compressed", summary.metadata)

        history = memory.messages(
            query=task_prompt if memory.retriever is not None else None,
            context_window_tokens=self.context_window_tokens,
            context_soft_cap_tokens=self.context_soft_cap_tokens,
        )[1:]
        duplicate_facts = {
            f"Session fact: {message['content']}" for message in history if message["role"] == "assistant"
        }
        return messages_text([
            message for message in history
            if message["role"] != "system" or message["content"] not in duplicate_facts
        ])

    def _execute_steps(
        self,
        task_prompt: str,
        steps: list[ExecutionStep],
        run_log: RunLog,
        *,
        session_context: str = "",
        active_skill: Skill | None = None,
        trace_id: str = "",
        workflow_span_id: str = "",
        stop_requested: Callable[[], bool] | None = None,
    ) -> None:
        self._step_executor.execute_steps(
            task_prompt,
            steps,
            run_log,
            session_context=session_context,
            active_skill=active_skill,
            trace_id=trace_id,
            workflow_span_id=workflow_span_id,
            stop_requested=stop_requested,
        )

    def _show_plan(self, steps: list[ExecutionStep]) -> None:
        self.console.progress("plan:")
        for step in steps:
            self.console.progress(f"{step.id}: {step.title or step.task}")

    def _planner(self) -> AgentSession:
        return self._subagent_by_role("planner")

    def _reviewer(self) -> AgentSession:
        return self._subagent_by_role("reviewer")

    def _workers(self) -> list[tuple[str, AgentSession]]:
        workers = [
            (spec.id, self.subagents[spec.id])
            for spec in self.subagent_specs
            if spec.role == "worker"
        ]
        if not workers:
            raise ValueError("no worker subagents are initialized")
        return workers

    def _subagent_by_role(self, role: str) -> AgentSession:
        for spec in self.subagent_specs:
            if spec.role == role:
                return self.subagents[spec.id]
        raise ValueError(f"no {role} subagent is initialized")

    def _subagent_id_by_role(self, role: str) -> str:
        for spec in self.subagent_specs:
            if spec.role == role:
                return spec.id
        raise ValueError(f"no {role} subagent is initialized")

    def _worker_task(
        self,
        task_prompt: str,
        step: ExecutionStep,
        attempt: int,
        feedback: str,
        dependency_context: str = "",
        session_context: str = "",
    ) -> str:
        feedback_block = f"\nReviewer feedback to address:\n{feedback}\n" if feedback else ""
        dependency_block = (
            f"\nCompleted dependency step context (first 500 characters):\n{dependency_context}\n"
            if dependency_context
            else ""
        )
        return (
            f"Original task:\n{task_prompt}\n\n"
            f"ExecutionStep {step.id}: {step.title or step.id}\n"
            f"{step.task}\n\n"
            f"Attempt: {attempt} of {self.max_step_attempts}."
            f"{dependency_block}"
            f"{feedback_block}"
            f"{prior_session_context_block(session_context)}"
        )

    def _dependency_context(self, step: ExecutionStep) -> str:
        return self._step_executor.dependency_context(step)

    @staticmethod
    def _review_task(
        task_prompt: str, step: ExecutionStep, worker_result: str, session_context: str = ""
    ) -> str:
        return (
            "Review this completed execution step. Return only the required JSON review object.\n\n"
            f"Original task:\n{task_prompt}\n\n"
            f"ExecutionStep {step.id}: {step.title or step.id}\n"
            f"{step.task}\n\n"
            f"Worker result:\n{worker_result}"
            f"{prior_session_context_block(session_context)}"
        )
__all__ = [
    "DEFAULT_SUBAGENTS",
    "ExecutionStep",
    "OrchestratorSession",
    "PrefixedConsole",
    "ReadOnlyTools",
    "ReviewDecision",
    "SerializedMutationTools",
    "StepStatus",
    "SubAgentSpec",
    "orchestrator_system_prompt",
    "parse_execution_plan",
    "parse_review_decision",
    "subagent_system_prompt",
    "summarize_execution",
]
