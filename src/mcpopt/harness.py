"""The agent loop under test (plan §4.1).

Deliberately minimal: a system prompt, a tool list, a task, parse the call, maybe
execute it, up to four turns. No agent framework, because the thing being
measured is the tool descriptions and any framework's own prompting would sit
between the descriptions and the result.

Three properties make the numbers trustworthy:

- **Deterministic.** T=0 for the agent under test, seed logged, every request
  cached on disk by (model, messages-hash) so re-runs are free and resumable.
- **Safe.** Write and destructive tools run in dry-run: the call is captured and
  scored, never executed. This is what makes the harness safe to point at a
  server you do not own.
- **Description-driven.** The tool block is built from the descriptions under
  test, so swapping description sets is the only thing that changes between
  conditions.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .classify import is_executable
from .llm import CompletionFn, first_text, parse_json_response
from .metrics import TaskOutcome
from .models import TaskRecord, ToolSpec

MAX_TURNS = 4

SYSTEM_PROMPT = """You are a tool-using assistant. Choose the single best tool for the user's
request and emit the call as JSON: {{"tool": "<name>", "args": {{...}}}}.

If no tool applies, emit {{"tool": null}} and nothing else. Do not explain your choice.

Available tools:
{tool_block}"""

SYSTEM_PROMPT_VERSION = "harness.system.v1"


def render_tool_block(
    specs: Sequence[ToolSpec], descriptions: Mapping[str, str] | None = None
) -> str:
    """The tool list as the agent sees it. Descriptions are the variable under test."""
    lines = []
    for spec in specs:
        desc = (descriptions or {}).get(spec.name, spec.description)
        params = ", ".join(
            f"{p.name}{'' if p.required else '?'}: {p.type}"
            + (f" ({'|'.join(str(e) for e in p.enum)})" if p.enum else "")
            for p in spec.params
        )
        lines.append(f"- {spec.name}({params}): {desc}".rstrip(": "))
    return "\n".join(lines)


def tool_block_tokens(
    specs: Sequence[ToolSpec], descriptions: Mapping[str, str] | None = None
) -> int:
    from .metrics import estimate_tokens

    return estimate_tokens(render_tool_block(specs, descriptions))


@dataclass
class Turn:
    prompt: str
    response: str
    tool: str | None
    args: dict[str, Any]
    executed: bool
    result_summary: str | None = None


@dataclass
class Trace:
    """One task's full transcript. The unit of failure clustering."""

    task_id: str
    turns: list[Turn] = field(default_factory=list)

    @property
    def first_tool(self) -> str | None:
        return self.turns[0].tool if self.turns else None

    @property
    def first_args(self) -> dict[str, Any]:
        return self.turns[0].args if self.turns else {}

    @property
    def made_any_call(self) -> bool:
        return any(t.tool is not None for t in self.turns)

    def summary(self, max_turns: int = 2) -> str:
        """A compact transcript for the rewriter prompt. Full traces are too long."""
        parts = []
        for i, t in enumerate(self.turns[:max_turns]):
            call = f"{t.tool}({json.dumps(t.args, default=str)})" if t.tool else "no call"
            parts.append(f"turn {i + 1}: {call}")
        return "; ".join(parts)


def _parse_call(text: str) -> tuple[str | None, dict[str, Any]]:
    try:
        obj = parse_json_response(text)
    except ValueError:
        return None, {}
    if not isinstance(obj, dict):
        return None, {}
    tool = obj.get("tool")
    return (tool if isinstance(tool, str) else None), (obj.get("args") or {})


async def run_task(
    task: TaskRecord,
    specs: Sequence[ToolSpec],
    completion: CompletionFn,
    descriptions: Mapping[str, str] | None = None,
    client: Any | None = None,
    model: str | None = None,
    max_turns: int = MAX_TURNS,
    execute: bool = True,
) -> Trace:
    """Run one task through the loop and return its trace.

    ``client=None`` means pure dry-run: every call is scored, none is executed.
    Even with a client, only tools that pass ``is_executable`` are ever called.
    """
    by_name = {s.name: s for s in specs}
    system = SYSTEM_PROMPT.format(tool_block=render_tool_block(specs, descriptions))
    trace = Trace(task_id=task.id)
    conversation = f"{system}\n\nUser request: {task.nl_task}"

    for _ in range(max_turns):
        kwargs: dict[str, Any] = {"temperature": 0.0}
        if model:
            kwargs["model"] = model
        response = first_text(completion(conversation, **kwargs))
        tool, args = _parse_call(response)

        executed = False
        result_summary = None
        spec = by_name.get(tool or "")
        if (
            tool is not None
            and execute
            and client is not None
            and spec is not None
            and is_executable(spec)
        ):
            try:
                result = await client.call_tool(tool, args)
                result_summary = str(result)[:500]
                executed = True
            except Exception as e:  # noqa: BLE001 - a failed call is data, not a crash
                result_summary = f"error: {e}"

        trace.turns.append(
            Turn(
                prompt=conversation,
                response=response,
                tool=tool,
                args=args,
                executed=executed,
                result_summary=result_summary,
            )
        )

        if tool is None or not executed:
            break
        conversation += (
            f"\n\nTool result: {result_summary}"
            '\n\nIf the request is satisfied, reply {"tool": null}.'
        )

    return trace


def score(task: TaskRecord, trace: Trace) -> TaskOutcome:
    """Turn a trace into the outcome the metrics module consumes."""
    return TaskOutcome(
        task_id=task.id,
        difficulty=task.difficulty,
        source=task.source,
        register_style=task.register_style,
        gt_tool=task.gt_tool,
        first_tool=trace.first_tool,
        emitted_args=trace.first_args,
        gt_args=task.gt_args,
        n_calls=max(1, sum(1 for t in trace.turns if t.tool is not None)),
        made_any_call=trace.made_any_call,
    )


@dataclass
class RunResult:
    outcomes: list[TaskOutcome]
    traces: dict[str, Trace]
    descriptions: dict[str, str]

    def failures(self) -> list[TaskOutcome]:
        return [o for o in self.outcomes if not o.selection_correct or not o.args_correct]


async def run_eval(
    tasks: Sequence[TaskRecord],
    specs: Sequence[ToolSpec],
    completion: CompletionFn,
    descriptions: Mapping[str, str] | None = None,
    client: Any | None = None,
    model: str | None = None,
    max_turns: int = MAX_TURNS,
) -> RunResult:
    """Run every task under one description set."""
    outcomes: list[TaskOutcome] = []
    traces: dict[str, Trace] = {}
    for task in tasks:
        trace = await run_task(
            task, specs, completion, descriptions, client, model=model, max_turns=max_turns
        )
        traces[task.id] = trace
        outcomes.append(score(task, trace))
    return RunResult(
        outcomes=outcomes,
        traces=traces,
        descriptions={s.name: (descriptions or {}).get(s.name, s.description) for s in specs},
    )


def current_descriptions(specs: Sequence[ToolSpec]) -> dict[str, str]:
    return {s.name: s.description for s in specs}
