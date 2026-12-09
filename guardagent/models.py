"""Core data models shared across the guardrail pipeline."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCategory(StrEnum):
    """Risk classification of a tool. Fixed in policy.yaml, never inferred by the LLM."""

    READ = "read"
    REVERSIBLE_WRITE = "reversible_write"
    IRREVERSIBLE = "irreversible"


class ToolSpec(BaseModel):
    """Static description of a registered tool: allowlist entry + JSON schema."""

    name: str
    description: str
    category: ToolCategory
    parameters: dict[str, Any] = Field(default_factory=dict)  # JSON Schema (object)


class ToolCall(BaseModel):
    """A proposal from the LLM to invoke a tool."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    reasoning: str = ""


class LLMResponse(BaseModel):
    """One step of the agent loop: either propose a tool call or finish."""

    kind: Literal["tool_call", "final"]
    call: ToolCall | None = None
    final: str = ""


class PolicyDecision(BaseModel):
    """Outcome of the deterministic guardrail pipeline for one proposal."""

    allowed: bool
    requires_approval: bool = False
    rule: str | None = None  # which rule fired, e.g. "allowlist" / "schema" / "refund_cap"
    reason: str = ""


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    TIMED_OUT = "timed_out"  # recorded distinctly, but executes nothing (fail-safe)


class ApprovalRequest(BaseModel):
    """A paused irreversible action waiting for a human decision."""

    id: str
    run_id: str
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    reasoning: str = ""
    status: ApprovalStatus = ApprovalStatus.PENDING
    requested_at: str  # ISO-8601 UTC
    decided_at: str | None = None
    approver: str | None = None
    decision_note: str = ""
