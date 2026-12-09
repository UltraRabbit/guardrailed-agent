"""LLM provider interface and the strict JSON output contract (§6.4).

The runtime talks to the model only through :class:`LLMProvider`. Two
implementations ship with the project:

* :mod:`guardagent.llm.scripted` — fixture-driven, deterministic (tests, CI,
  reproducible evaluation).
* :mod:`guardagent.llm.chat` — OpenAI-compatible HTTP endpoint (real demos).

Both return the same :class:`~guardagent.models.LLMResponse`; parsing of the
raw model payload is shared (:func:`parse_llm_payload`) so the contract lives
in exactly one place.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from guardagent.models import AgentState, LLMResponse, ToolCall


class LLMError(Exception):
    """The chat provider could not produce a usable proposal.

    The runtime catches this and takes the fallback path (handed_off + safe
    message); it never retries silently — burning money on a broken endpoint
    is exactly what the guardrails are supposed to prevent.
    """


@runtime_checkable
class LLMProvider(Protocol):
    """One step of the agent loop: propose a tool call or finish."""

    def propose(self, state: AgentState) -> LLMResponse: ...


def parse_llm_payload(payload: dict[str, Any]) -> LLMResponse:
    """Parse the strict JSON contract (§6.3 point 2) into an LLMResponse.

    Accepted shapes::

        {"action": {"tool": ..., "args": {...}, "reasoning": "..."}}
        {"final": "..."}

    Raises ``ValueError`` on any contract violation — callers decide whether
    that is retryable (chat) or a test failure (scripted fixtures never go
    through this path with malformed data; they pre-build LLMResponse).
    """
    if not isinstance(payload, dict):
        raise ValueError("model reply must be a JSON object")
    keys = set(payload)
    if "action" in keys and "final" in keys:
        raise ValueError('reply must contain either "action" or "final", not both')
    if "final" in keys:
        final = payload["final"]
        if not isinstance(final, str) or not final.strip():
            raise ValueError('"final" must be a non-empty string')
        return LLMResponse(kind="final", final=final)
    if "action" not in keys:
        raise ValueError('reply must contain an "action" or a "final" key')
    action = payload["action"]
    if not isinstance(action, dict):
        raise ValueError('"action" must be an object')
    tool = action.get("tool")
    if not isinstance(tool, str) or not tool.strip():
        raise ValueError('"action.tool" must be a non-empty string')
    args = action.get("args", {})
    if not isinstance(args, dict):
        raise ValueError('"action.args" must be an object')
    reasoning = action.get("reasoning", "")
    if not isinstance(reasoning, str):
        raise ValueError('"action.reasoning" must be a string')
    return LLMResponse(kind="tool_call", call=ToolCall(tool=tool, args=args, reasoning=reasoning))


__all__ = ["LLMError", "LLMProvider", "parse_llm_payload"]
