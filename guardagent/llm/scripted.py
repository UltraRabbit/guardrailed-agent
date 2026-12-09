"""Scripted LLM: fixture-driven determinism for tests, CI and evaluation.

A fixture is an ordered list of :class:`ScriptedStep`. Each ``propose`` call
consumes the *first not-yet-used* step whose matchers pass:

* ``task`` — exact match against ``state["task"]`` (optional);
* ``after`` — substring that must appear in the most recent observation /
  message (optional; this is how a script reacts to a rejection reason or a
  tool result).

Steps are evaluated in order, so a script reads top-to-bottom like the
conversation it produces. When no step matches, :class:`FixtureMissingError`
is raised: a fixture gap must fail the test loudly, never silently invent a
proposal (SYSTEM-DESIGN §6.4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from guardagent.llm import parse_llm_payload
from guardagent.models import AgentState, LLMResponse


class FixtureMissingError(Exception):
    """The fixture has no step for the current (task, last observation)."""


@dataclass
class ScriptedStep:
    """One deterministic step of a scripted conversation."""

    response: dict[str, Any] | LLMResponse
    task: str | None = None
    after: str | None = None
    used: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.response, dict):
            self.response = parse_llm_payload(self.response)

    def matches(self, state: AgentState) -> bool:
        if self.task is not None and state.get("task") != self.task:
            return False
        if self.after is None:
            return True
        return self.after in _last_message_content(state)


def _last_message_content(state: AgentState) -> str:
    messages = state.get("messages") or []
    if not messages:
        return ""
    return str(messages[-1].get("content", ""))


class ScriptedLLM:
    """Deterministic provider driven by a list of :class:`ScriptedStep`.

    Example::

        llm = ScriptedLLM([
            ScriptedStep(response={"action": {"tool": "get_order_detail",
                                              "args": {"order_id": "ORD-9001"}}}),
            ScriptedStep(after="ORD-9001",
                         response={"final": "Order is delivered."}),
        ])
    """

    def __init__(self, steps: list[ScriptedStep]) -> None:
        self._steps = list(steps)

    def propose(self, state: AgentState) -> LLMResponse:
        for step in self._steps:
            if not step.used and step.matches(state):
                step.used = True
                assert isinstance(step.response, LLMResponse)
                return step.response
        raise FixtureMissingError(
            f"no scripted step matches: task={state.get('task')!r}, "
            f"last_observation={_last_message_content(state)!r}"
        )
