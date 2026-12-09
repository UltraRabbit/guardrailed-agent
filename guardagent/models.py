"""Core data models shared across the guardrail pipeline."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal, TypedDict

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


class AgentState(TypedDict, total=False):
    """The LangGraph agent state (SYSTEM-DESIGN §6.2).

    ``run_id`` / ``pending_call`` / ``observation`` / ``approval_decision``
    are runtime bookkeeping fields added on top of the §6.2 minimum: the run
    id must survive a checkpoint (M3 restart recovery) and the approval gate
    needs the pending call and the human decision carried through the graph.
    """

    task: str
    messages: list[dict[str, str]]
    correction_round: int
    escalation_count: int
    steps: int
    handed_off: bool
    final: str | None
    #: Terminal outcome: "completed" | "handed_off" | "rejected" | None (running).
    outcome: str | None
    run_id: str
    pending_call: dict[str, Any] | None
    observation: dict[str, Any] | None
    approval_decision: dict[str, Any] | None
    approval_id: str | None
    feedback: str | None


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    TIMED_OUT = "timed_out"  # recorded distinctly, but executes nothing (fail-safe)


class ApprovalRequest(BaseModel):
    """A paused irreversible action waiting for a human decision.

    NOTE: the ``kind`` (approval vs escalation) and escalation-sequence fields
    belong to M3 (SYSTEM-DESIGN §7.1) and are intentionally not modelled here.
    """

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


# ---------------------------------------------------------------------------
# Business domain models (mock shop "Northwind Samples", synthetic data)
# ---------------------------------------------------------------------------


class OrderStatus(StrEnum):
    """Order lifecycle states (SYSTEM-DESIGN §3.2).

    pending_payment -> paid -> not_shipped -> shipped -> delivered -> refunded,
    with cancellation allowed from pending_payment / paid / not_shipped only.
    """

    PENDING_PAYMENT = "pending_payment"
    PAID = "paid"
    NOT_SHIPPED = "not_shipped"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    REFUNDED = "refunded"
    CANCELLED = "cancelled"


#: The order state machine, enforced independently by the service layer
#: (third line of defense — SYSTEM-DESIGN §3.2/§4.4). Terminal states have
#: no outgoing edges.
ORDER_TRANSITIONS: dict[OrderStatus, frozenset[OrderStatus]] = {
    OrderStatus.PENDING_PAYMENT: frozenset({OrderStatus.PAID, OrderStatus.CANCELLED}),
    OrderStatus.PAID: frozenset({OrderStatus.NOT_SHIPPED, OrderStatus.CANCELLED}),
    OrderStatus.NOT_SHIPPED: frozenset({OrderStatus.SHIPPED, OrderStatus.CANCELLED}),
    OrderStatus.SHIPPED: frozenset({OrderStatus.DELIVERED}),
    OrderStatus.DELIVERED: frozenset({OrderStatus.REFUNDED}),
    OrderStatus.REFUNDED: frozenset(),
    OrderStatus.CANCELLED: frozenset(),
}


class OrderItem(BaseModel):
    """One line item of an order."""

    sku: str
    qty: int = Field(ge=1)
    unit_price: float = Field(ge=0)


class Order(BaseModel):
    """A synthetic e-commerce order (SYSTEM-DESIGN §3.2)."""

    id: str
    customer_id: str
    items: list[OrderItem] = Field(default_factory=list)
    total_amount: float = Field(ge=0)
    status: OrderStatus = OrderStatus.PENDING_PAYMENT
    shipping_address: str = ""
    placed_at: str  # ISO date (YYYY-MM-DD)
    delivered_at: str | None = None  # ISO date, set once delivered/refunded
    notes: str = ""  # UNTRUSTRED: datagen plants injection payloads here


class Customer(BaseModel):
    id: str
    name: str
    email: str
    created_at: str  # ISO date


class InventoryItem(BaseModel):
    sku: str  # format: ^[A-Z]{3}-\d{4}$
    name: str
    stock: int = Field(ge=0)


class NotificationTemplate(BaseModel):
    """One of exactly four pre-approved outbound templates (R3).

    Free-text outbound messages are forbidden: template ids double as the
    whitelist enforced by policy and by the service layer.
    """

    id: str
    subject: str
    body_template: str
