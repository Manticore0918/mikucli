from __future__ import annotations

from mikucli.react import BASE_AGENT_INSTRUCTIONS

from .models import DEFAULT_SUBAGENTS, ExecutionStep, SubAgentSpec


READ_ONLY_AGENT_INSTRUCTIONS = """You may use only the tools made available to you. Those tools are read-only inspection tools. Do not write files, run shell commands, save memory, or perform external mutation.
Return the requested JSON or concise answer from the information the orchestrator gives you and any read-only inspection you perform.
Do not reveal raw internal reasoning or chain-of-thought.
"""


def prior_session_context_block(session_context: str) -> str:
    return f"\nPrior session context:\n{session_context}\n" if session_context else ""


def orchestrator_system_prompt(subagents: tuple[SubAgentSpec, ...] = DEFAULT_SUBAGENTS) -> str:
    roster = "\n".join(f"- {agent.id} ({agent.role}): {agent.purpose}" for agent in subagents)
    return f"""You are mikucli's orchestrator, the main agent for the user's session.

Coordinate this Orchestrator-SubAgent team:
{roster}

Workflow:
1. Ask the planner for a JSON execution plan.
2. Translate that plan into ExecutionStep objects with dependency relations.
3. Run dependency-ready steps through workers. Steps in the same dependency batch may run simultaneously, but serialize non-read-only tool calls across workers.
4. Ask the reviewer to review each completed step. Retry rejected steps with reviewer feedback.
5. Skip steps blocked by failed or skipped dependencies.
6. Summarize every step status and result into session memory before answering the user.

{BASE_AGENT_INSTRUCTIONS}
"""


def subagent_system_prompt(spec: SubAgentSpec) -> str:
    if spec.role == "planner":
        return f"""You are {spec.id}, the planner subagent in mikucli's Orchestrator-SubAgent team.

Return only a JSON object with this shape:
{{
  "steps": [
    {{
      "id": "step-1",
      "title": "Short title",
      "task": "Concrete task for a worker",
      "depends_on": []
    }}
  ]
}}

Use stable step ids. Put prerequisite step ids in "depends_on". Do not include markdown fences or explanatory prose.

{READ_ONLY_AGENT_INSTRUCTIONS}
"""
    if spec.role == "reviewer":
        return f"""You are {spec.id}, the reviewer subagent in mikucli's Orchestrator-SubAgent team.

Review only the completed step the orchestrator gives you. Return only a JSON object with this shape:
{{
  "approved": true,
  "summary": "Concise review summary",
  "issues": ["issue 1", "issue 2"],
  "suggestions": ["suggestion 1", "suggestion 2"]
}}

Set "approved" to false when the worker must rerun the step. Put concrete defects in "issues" and actionable fixes in "suggestions".
Treat recorded worker tool results as evidence. Never repeat a tool call that the user denied or that the original task limits to one attempt.

{READ_ONLY_AGENT_INSTRUCTIONS}
"""
    return f"""You are {spec.id}, a worker subagent in mikucli's Orchestrator-SubAgent team.

Execute only the step delegated by the orchestrator. Return a concise result that includes concrete findings, changed files when relevant, verification performed, and blockers.

{BASE_AGENT_INSTRUCTIONS}
"""


def worker_task(
    task_prompt: str,
    step: ExecutionStep,
    attempt: int,
    max_step_attempts: int,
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
        f"Attempt: {attempt} of {max_step_attempts}."
        f"{dependency_block}"
        f"{feedback_block}"
        f"{prior_session_context_block(session_context)}"
    )


def review_task(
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
