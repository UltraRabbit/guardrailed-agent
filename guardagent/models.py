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
    #: M3 escalation flow (§7.6): the open escalation ticket id and why the
    #: escalation was opened (drives the terminal wording after a human
    #: take_over / reject / timeout).
    escalation_id: str | None
    escalation_origin: str | None
    #: True once a non-read tool has succeeded in this run. The fallback
    #: wording must stay truthful: after a side effect, "no changes were
    #: made" would be a lie (§6.5).
    side_effects_made: bool


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    TIMED_OUT = "timed_out"  # recorded distinctly, but executes nothing (fail-safe)
    #: kind=escalation only: a human replied with information and the task
    #: continues with it as an observation (never as permission, invariant 6).
    REPLIED = "replied"
    #: kind=escalation only: a human took over; terminal handed_off.
    TAKEN_OVER = "taken_over"


#: Decisions a human may record on a kind=approval ticket (§7.1).
APPROVAL_HUMAN_DECISIONS = frozenset({"approve", "reject"})
#: Decisions a human may record on a kind=escalation ticket (§7.1/§7.6).
ESCALATION_HUMAN_DECISIONS = frozenset({"reply", "take_over", "reject"})
#: System-side decisions (timeout sweep / escalation-cap backstop); never
#: offered to humans, always audited with approver="system".
SYSTEM_DECISIONS = frozenset({"timed_out", "backstop"})


def valid_decisions_for(kind: str) -> frozenset[str]:
    """The full decision vocabulary for a ticket kind (human + system)."""
    human = APPROVAL_HUMAN_DECISIONS if kind == "approval" else ESCALATION_HUMAN_DECISIONS
    return human | SYSTEM_DECISIONS


class ApprovalRequest(BaseModel):
    """A ticket waiting for a human decision (SYSTEM-DESIGN §7.1).

    Two kinds share this model and the same store/decision entry point:

    * ``kind="approval"`` — a paused irreversible action (approve/reject);
    * ``kind="escalation"`` — a help/return ticket (§7.6): reply (the task
      continues with the human's information, which is *not* permission),
      take_over, reject, or a system-side timed_out / backstop.
    """

    id: str
    run_id: str
    #: LangGraph thread the ticket belongs to; ``thread_id == run_id`` in this
    #: project, kept as its own column per the §3.3 store layout.
    thread_id: str = ""
    kind: str = "approval"  # "approval" | "escalation"
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    reasoning: str = ""
    status: ApprovalStatus = ApprovalStatus.PENDING
    requested_at: str  # ISO-8601 UTC
    decided_at: str | None = None
    approver: str | None = None
    decision_note: str = ""
    #: kind=escalation only: the information the human sent back with a reply.
    info: str = ""
    #: kind=escalation only: which escalation of this run this ticket is (1-based).
    escalation_seq: int | None = None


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
