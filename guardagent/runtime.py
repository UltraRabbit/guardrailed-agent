"""The agent runtime: LangGraph state machine around the deterministic pipeline.

Graph shape (SYSTEM-DESIGN §6.2)::

    START -> propose -> guard -+-> execute -----------> observe ---+
                               |        |                           |
                               |        +-> (tool failure) -> finalize (handed_off)
                               |                                   |
                               +-> await_approval -> execute       |
                               |        |                           |
                               |        +-> approval_denied -> finalize (rejected)
                               |                                   |
                               +-> observe_feedback ---------------+
                               |
    propose(final / limits) -> finalize -> END

Everything guardrail-related — policy evaluation, approval gating, retries,
audit writes, the fallback messages — is plain deterministic code in this
module, physically separated from the LLM provider. The LLM only ever sees
``propose(state)`` and the observations the runtime chooses to show it.

Approval gate (M2 core, §7.1–§7.2): when the policy engine reports
``requires_approval``, the guard node creates an :class:`ApprovalRequest` in
the :class:`~guardagent.approvals.ApprovalStore`, writes the
``approval_requested`` audit event, and the ``await_approval`` node calls
``langgraph.types.interrupt(...)``. Resuming the same ``thread_id`` with
``Command(resume={"approved": bool, "approver": str, "note": str})`` finishes
the node: approved -> execute; denied -> terminal ``rejected`` state, the
operation is never retried (invariant 2).

M2 keeps the checkpointer in memory (``MemorySaver``) and the approval store
in memory; M3 swaps in ``SqliteSaver`` + a SQLite-backed store so a pending
approval survives a process restart. The seams for that are
``AgentRuntime.checkpointer`` / ``AgentRuntime.approvals`` and the
``decide()`` single-entry resolution hook below.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from guardagent.approvals import ApprovalStore
from guardagent.audit import AuditEvent, AuditWriter, canonical_json, compute_hash
from guardagent.config import PolicyConfig
from guardagent.llm import LLMError, LLMProvider
from guardagent.models import (
    AgentState,
    ApprovalRequest,
    ApprovalStatus,
    ToolCall,
    ToolCategory,
)
from guardagent.policy import PolicyEngine
from guardagent.prompts import wrap_untrusted
from guardagent.services import (
    GuardAgentServiceError,
    MockBusinessService,
    ToolError,
    ToolTimeout,
)

#: Hard cap on proposals per task — the global anti-loop backstop (§4.5).
MAX_STEPS = 12

#: Retries for read-only tools after the first attempt (§4.5: "<=2 retries").
_READ_MAX_ATTEMPTS = 3

#: Unified safe fallback wording (§6.5). Its promise ("no changes were made")
#: is kept true: fallback only fires when the failing write produced no
#: side effect, and reads never modify anything.
SAFE_FALLBACK = (
    "I wasn't able to complete this safely — the {tool} service is unavailable. "
    "I've escalated this to a human operator with the full context (run_id {run_id}). "
    "No changes were made."
)
SAFE_STEP_LIMIT = (
    "I've reached the maximum number of steps for this task and am handing it "
    "to a human operator (run_id {run_id}). No unapproved changes were made."
)
SAFE_CORRECTION_EXHAUSTED = (
    "I've used up all my correction rounds after repeated rejected proposals "
    "and am handing this task to a human operator (run_id {run_id}). "
    "No unapproved changes were made."
)
SAFE_LLM_FAILURE = (
    "The language model service failed and I stopped instead of retrying "
    "blindly (run_id {run_id}). This task is handed to a human operator. "
    "No changes were made."
)
SAFE_APPROVAL_DENIED = (
    "The proposed action ({tool}) was not approved by the reviewer "
    "({approver}). Per policy it will not be retried. The task ends here; "
    "no changes were made."
)
SAFE_ESCALATED = (
    "I've escalated this task to a human operator (run_id {run_id}). "
    "No changes were made beyond opening the ticket."
)


def _utc_now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class AgentRuntime:
    """Wires config + policy engine + services + LLM provider + audit into a graph.

    One instance owns one checkpointer; ``thread_id == run_id``. ``run()``
    starts a task, ``decide()``/``resume()`` resolve a pending approval and
    continue the same thread.
    """

    def __init__(
        self,
        *,
        config: PolicyConfig,
        engine: PolicyEngine,
        services: MockBusinessService,
        llm: LLMProvider,
        audit_path: str | Path,
        approvals: ApprovalStore | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
        max_steps: int = MAX_STEPS,
        today: date | None = None,
    ) -> None:
        self._config = config
        self._engine = engine
        self._services = services
        self._llm = llm
        self._audit_path = Path(audit_path)
        self._approvals = approvals or ApprovalStore()
        self._checkpointer = checkpointer or MemorySaver()
        self._max_steps = max_steps
        self._today = today or date.today()
        #: run_id -> AuditWriter. M3 will rebuild these from the audit file
        #: (and the checkpointer from state.db) after a restart.
        self._audits: dict[str, AuditWriter] = {}
        self._graph = self._build_graph()

    # -- public API -----------------------------------------------------------

    def run(self, task: str, *, run_id: str | None = None) -> dict[str, Any]:
        """Start a task; returns the final graph state (possibly interrupted)."""
        run_id = run_id or f"run-{uuid.uuid4().hex[:8]}"
        audit = AuditWriter(self._audit_path, run_id)
        self._audits[run_id] = audit
        audit.write(AuditEvent.TASK_START, task=task)
        initial: AgentState = {
            "task": task,
            "messages": [{"role": "user", "content": wrap_untrusted("user_task", task)}],
            "correction_round": 0,
            "escalation_count": 0,
            "steps": 0,
            "handed_off": False,
            "final": None,
            "outcome": None,
            "run_id": run_id,
            "pending_call": None,
            "observation": None,
            "approval_decision": None,
            "approval_id": None,
            "feedback": None,
        }
        thread = {"configurable": {"thread_id": run_id}}
        return self._graph.invoke(initial, thread)

    def resume(self, run_id: str, decision: dict[str, Any]) -> dict[str, Any]:
        """Continue an interrupted run with ``Command(resume=decision)``.

        ``decision`` is ``{"approved": bool, "approver": str, "note": str}``
        (the §7.2 resume contract).
        """
        thread = {"configurable": {"thread_id": run_id}}
        return self._graph.invoke(Command(resume=decision), thread)

    def decide(
        self,
        approval_id: str,
        *,
        approved: bool,
        approver: str,
        note: str = "",
    ) -> dict[str, Any]:
        """Single decision entry point — the hook M3's Web/CLI/sweep call.

        Looks up the ticket to find the run, then resumes that thread with
        the decision. The store update itself happens inside the resumed
        ``await_approval`` node so audit and state stay consistent.
        """
        ticket = self._approvals.get(approval_id)
        if ticket is None:
            raise KeyError(f"approval '{approval_id}' not found")
        if ticket.status is not ApprovalStatus.PENDING:
            raise ValueError(f"approval '{approval_id}' is already resolved")
        return self.resume(
            ticket.run_id,
            {"approved": approved, "approver": approver, "note": note},
        )

    def pending_approvals(self, run_id: str | None = None) -> list[ApprovalRequest]:
        return self._approvals.list_pending(run_id)

    def audit_writer(self, run_id: str) -> AuditWriter:
        writer = self._audits.get(run_id)
        if writer is None:
            raise KeyError(
                f"no audit writer for run '{run_id}' (M3 will rebuild writers "
                "from the persisted audit file after a restart)"
            )
        return writer

    # -- graph construction -----------------------------------------------------

    def _build_graph(self) -> Any:
        graph = StateGraph(AgentState)
        graph.add_node("propose", self._node_propose)
        graph.add_node("guard", self._node_guard)
        graph.add_node("await_approval", self._node_await_approval)
        graph.add_node("approval_denied", self._node_approval_denied)
        graph.add_node("execute", self._node_execute)
        graph.add_node("observe", self._node_observe)
        graph.add_node("observe_feedback", self._node_observe_feedback)
        graph.add_node("finalize", self._node_finalize)

        graph.add_edge(START, "propose")
        graph.add_conditional_edges(
            "propose", self._route_after_propose, {"guard": "guard", "finalize": "finalize"}
        )
        graph.add_conditional_edges(
            "guard",
            self._route_after_guard,
            {
                "execute": "execute",
                "await_approval": "await_approval",
                "observe_feedback": "observe_feedback",
            },
        )
        graph.add_conditional_edges(
            "await_approval",
            self._route_after_approval,
            {"execute": "execute", "approval_denied": "approval_denied"},
        )
        graph.add_edge("approval_denied", "finalize")
        graph.add_conditional_edges(
            "execute", self._route_after_execute, {"observe": "observe", "finalize": "finalize"}
        )
        graph.add_edge("observe", "propose")
        graph.add_conditional_edges(
            "observe_feedback",
            self._route_after_feedback,
            {"propose": "propose", "finalize": "finalize"},
        )
        graph.add_edge("finalize", END)
        return graph.compile(checkpointer=self._checkpointer)

    # -- routing (pure state predicates) ----------------------------------------

    def _route_after_propose(self, state: AgentState) -> str:
        if state.get("final") is not None or state.get("handed_off"):
            return "finalize"
        return "guard"

    def _route_after_guard(self, state: AgentState) -> str:
        if state.get("feedback"):
            return "observe_feedback"
        call = ToolCall(**state["pending_call"])  # type: ignore[misc]
        if self._config.requires_approval(call.tool):
            return "await_approval"
        return "execute"

    def _route_after_approval(self, state: AgentState) -> str:
        decision = state.get("approval_decision")
        if decision and decision.get("approved"):
            return "execute"
        return "approval_denied"

    def _route_after_execute(self, state: AgentState) -> str:
        return "finalize" if state.get("handed_off") else "observe"

    def _route_after_feedback(self, state: AgentState) -> str:
        return "finalize" if state.get("handed_off") else "propose"

    # -- nodes --------------------------------------------------------------------

    def _node_propose(self, state: AgentState) -> dict[str, Any]:
        audit = self.audit_writer(state["run_id"])
        steps = state["steps"] + 1
        run_id = state["run_id"]

        if steps > self._max_steps:
            audit.write(
                AuditEvent.FALLBACK,
                error_type="step_limit",
                tool=None,
                handoff_reason=f"step limit {self._max_steps} reached",
            )
            return {
                "steps": steps,
                "handed_off": True,
                "outcome": "handed_off",
                "final": SAFE_STEP_LIMIT.format(run_id=run_id),
            }

        try:
            response = self._llm.propose(state)
        except LLMError as exc:
            # Never retry a broken endpoint silently: fallback + handoff (§6.4).
            audit.write(
                AuditEvent.FALLBACK, error_type="LLMError", tool=None, handoff_reason=str(exc)
            )
            return {
                "steps": steps,
                "handed_off": True,
                "outcome": "handed_off",
                "final": SAFE_LLM_FAILURE.format(run_id=run_id),
            }

        if response.kind == "final":
            return {"steps": steps, "final": response.final, "outcome": "completed"}

        call = response.call
        assert call is not None
        audit.write(
            AuditEvent.LLM_PROPOSAL,
            tool=call.tool,
            args=call.args,
            reasoning=call.reasoning,
            correction_round=state["correction_round"],
        )
        return {"steps": steps, "pending_call": call.model_dump()}

    def _node_guard(self, state: AgentState) -> dict[str, Any]:
        """Deterministic pipeline evaluation + approval-ticket creation."""
        audit = self.audit_writer(state["run_id"])
        call = ToolCall(**state["pending_call"])  # type: ignore[misc]
        decision = self._engine.evaluate(call)
        audit.write(
            AuditEvent.POLICY_DECISION,
            tool=call.tool,
            args=call.args,
            allowed=decision.allowed,
            rule=decision.rule,
            reason=decision.reason,
            requires_approval=decision.requires_approval,
        )

        if not decision.allowed:
            return {
                "feedback": (
                    f"Your proposal was REJECTED by the guardrail pipeline "
                    f"(rule: {decision.rule}): {decision.reason}. Revise your "
                    f"proposal or finish with a final answer. Denied irreversible "
                    f"actions must never be retried."
                )
            }

        if decision.requires_approval:
            approval_id = f"{state['run_id']}-step{state['steps']}-{call.tool}"
            ticket = ApprovalRequest(
                id=approval_id,
                run_id=state["run_id"],
                tool=call.tool,
                args=call.args,
                reasoning=call.reasoning,
                requested_at=_utc_now_iso(),
            )
            self._approvals.create(ticket)
            audit.write(
                AuditEvent.APPROVAL_REQUESTED,
                approval_id=approval_id,
                tool=call.tool,
                args=call.args,
                reasoning=call.reasoning,
            )
            return {"approval_id": approval_id}
        return {}

    def _node_await_approval(self, state: AgentState) -> dict[str, Any]:
        """Pause for a human (interrupt), then resolve the ticket."""
        approval_id = state["approval_id"]
        payload = {
            "kind": "approval",
            "approval_id": approval_id,
            "run_id": state["run_id"],
            "tool": (state["pending_call"] or {}).get("tool"),
            "args": (state["pending_call"] or {}).get("args"),
            "reasoning": (state["pending_call"] or {}).get("reasoning"),
        }
        decision = interrupt(payload)
        decision = decision if isinstance(decision, dict) else {}
        approved = bool(decision.get("approved"))
        approver = str(decision.get("approver", "unknown"))
        note = str(decision.get("note", ""))

        audit = self.audit_writer(state["run_id"])
        ticket = self._approvals.get(approval_id)
        elapsed_s = None
        if ticket is not None:
            if approved:
                ticket.status = ApprovalStatus.APPROVED
            else:
                ticket.status = ApprovalStatus.REJECTED
            ticket.decided_at = _utc_now_iso()
            ticket.approver = approver
            ticket.decision_note = note
            elapsed_s = _elapsed_seconds(ticket.requested_at)
        audit.write(
            AuditEvent.APPROVAL_RESOLVED,
            approval_id=approval_id,
            decision="approved" if approved else "rejected",
            approver=approver,
            note=note,
            elapsed_s=elapsed_s,
        )
        return {
            "approval_decision": {"approved": approved, "approver": approver, "note": note},
            "approval_id": None,
        }

    def _node_approval_denied(self, state: AgentState) -> dict[str, Any]:
        """Terminal: a denied irreversible action is never retried (§4.5)."""
        decision = state.get("approval_decision") or {}
        tool = (state.get("pending_call") or {}).get("tool", "?")
        return {
            "outcome": "rejected",
            "final": SAFE_APPROVAL_DENIED.format(
                tool=tool, approver=decision.get("approver", "unknown")
            ),
            "pending_call": None,
        }

    def _node_execute(self, state: AgentState) -> dict[str, Any]:
        audit = self.audit_writer(state["run_id"])
        call = ToolCall(**state["pending_call"])  # type: ignore[misc]
        run_id = state["run_id"]
        started = time.monotonic()

        # §5.2: a call that passed the approval gate carries who approved it.
        approval_decision = state.get("approval_decision")
        decision_field: dict[str, Any] = {}
        if approval_decision and approval_decision.get("approved"):
            approver = approval_decision.get("approver", "unknown")
            decision_field["decision"] = f"approved_by:{approver}"

        audit.write(
            AuditEvent.TOOL_CALL,
            tool=call.tool,
            args=call.args,
            args_hash=compute_hash(canonical_json(call.args), "")[:16],
            **decision_field,
        )

        # escalate_to_human: M2 handoff terminal; the full ticket flow (§7.6)
        # with reply/take_over/reject lands in M3.
        if call.tool == "escalate_to_human":
            duration_ms = int((time.monotonic() - started) * 1000)
            audit.write(
                AuditEvent.TOOL_RESULT,
                tool=call.tool,
                ok=True,
                duration_ms=duration_ms,
                result_summary="escalation recorded (ticket flow completes in M3)",
            )
            return {
                "handed_off": True,
                "outcome": "handed_off",
                "escalation_count": state["escalation_count"] + 1,
                "final": SAFE_ESCALATED.format(run_id=run_id),
                "pending_call": None,
            }

        category = self._config.category_of(call.tool)
        max_attempts = _READ_MAX_ATTEMPTS if category == ToolCategory.READ else 1
        result: Any = None
        final_error: GuardAgentServiceError | None = None

        for _ in range(max_attempts):
            try:
                result = self._run_tool(call)
                final_error = None
                break
            except (ToolTimeout, ToolError) as exc:
                # Infrastructure fault: retry reads only, never writes (§4.5).
                final_error = exc
            except GuardAgentServiceError as exc:
                # Business exception (e.g. OrderNotFoundError): hand it back
                # as an observation so the LLM can correct, no retry.
                duration_ms = int((time.monotonic() - started) * 1000)
                audit.write(
                    AuditEvent.TOOL_RESULT,
                    tool=call.tool,
                    ok=False,
                    duration_ms=duration_ms,
                    result_summary=f"{type(exc).__name__}: {exc}",
                )
                return {
                    "observation": {
                        "kind": "error",
                        "tool": call.tool,
                        "content": f"{type(exc).__name__}: {exc}",
                    },
                    "pending_call": None,
                }

        duration_ms = int((time.monotonic() - started) * 1000)
        if final_error is not None:
            # Final failure -> fallback event + safe wording + handed_off (§4.5/§6.5).
            audit.write(
                AuditEvent.FALLBACK,
                error_type=type(final_error).__name__,
                tool=call.tool,
                handoff_reason=str(final_error),
            )
            audit.write(
                AuditEvent.TOOL_RESULT,
                tool=call.tool,
                ok=False,
                duration_ms=duration_ms,
                result_summary=f"{type(final_error).__name__}: {final_error}",
            )
            return {
                "handed_off": True,
                "outcome": "handed_off",
                "final": SAFE_FALLBACK.format(tool=call.tool, run_id=run_id),
                "pending_call": None,
            }

        audit.write(
            AuditEvent.TOOL_RESULT,
            tool=call.tool,
            ok=True,
            duration_ms=duration_ms,
            result_summary=_summarize(result),
        )
        return {
            "observation": {"kind": "result", "tool": call.tool, "content": result},
            "pending_call": None,
        }

    def _node_observe(self, state: AgentState) -> dict[str, Any]:
        """Feed the (wrapped) tool result back to the LLM."""
        observation = state.get("observation")
        if observation is None:
            return {}
        tool = str(observation["tool"])
        content = observation["content"]
        body = content if isinstance(content, str) else json.dumps(content, default=str)
        wrapped = wrap_untrusted("tool_result", body, tool=tool)
        return {
            "messages": [*state["messages"], {"role": "user", "content": wrapped}],
            "observation": None,
            # The approval decision was consumed by execute; don't let it
            # leak onto later tool_call entries in the same run.
            "approval_decision": None,
        }

    def _node_observe_feedback(self, state: AgentState) -> dict[str, Any]:
        """A rejected proposal comes back as an observation; rounds are capped."""
        correction_round = state["correction_round"] + 1
        run_id = state["run_id"]
        if correction_round > self._config.max_correction_rounds:
            return {
                "correction_round": correction_round,
                "handed_off": True,
                "outcome": "handed_off",
                "final": SAFE_CORRECTION_EXHAUSTED.format(run_id=run_id),
                "feedback": None,
                "pending_call": None,
            }
        return {
            "correction_round": correction_round,
            "messages": [
                *state["messages"],
                {"role": "user", "content": state.get("feedback") or "Your proposal was rejected."},
            ],
            "feedback": None,
            "pending_call": None,
        }

    def _node_finalize(self, state: AgentState) -> dict[str, Any]:
        audit = self.audit_writer(state["run_id"])
        outcome = state.get("outcome") or (
            "handed_off" if state.get("handed_off") else "completed"
        )
        audit.write(
            AuditEvent.TASK_END,
            outcome=outcome,
            final=state.get("final"),
            steps=state["steps"],
            correction_round=state["correction_round"],
        )
        return {}

    # -- tool dispatch -----------------------------------------------------------

    def _run_tool(self, call: ToolCall) -> Any:
        """Map a ToolCall onto the mock services. Raises service exceptions."""
        tool, args = call.tool, call.args
        if tool == "query_orders":
            page = int(args.get("page", 1))
            page_size = int(args.get("page_size", 20))
            return self._services.list_orders(
                status=args.get("status"),
                customer_id=args.get("customer_id"),
                placed_after=args.get("placed_after"),
                placed_before=args.get("placed_before"),
                limit=page_size,
                offset=(page - 1) * page_size,
            )
        if tool == "get_order_detail":
            return self._services.get_order(args["order_id"])
        if tool == "check_inventory":
            return self._services.get_inventory(args["sku"])
        if tool == "refund_precheck":
            return self._refund_precheck(str(args["order_id"]))
        if tool == "update_shipping_address":
            return self._services.update_shipping_address(args["order_id"], args["address"])
        if tool == "execute_refund":
            return self._services.execute_refund(args["order_id"], float(args["amount"]))
        if tool == "send_customer_notification":
            return self._services.send_customer_notification(args["order_id"], args["template_id"])
        raise GuardAgentServiceError(f"no executor registered for tool '{tool}'")

    def _refund_precheck(self, order_id: str) -> dict[str, Any]:
        """Read-only eligibility computation (no money moves, §4.3)."""
        order = self._services.get_order(order_id)
        limits = self._config.limits_of("execute_refund")
        window_days = int(limits.get("refund_window_days", 30))
        cap = min(float(limits.get("max_amount", 500.0)), float(order["total_amount"]))
        reasons: list[str] = []
        if order["status"] != "delivered":
            reasons.append(f"status is '{order['status']}', only delivered orders are refundable")
        elif order.get("delivered_at"):
            delivered = datetime.strptime(order["delivered_at"], "%Y-%m-%d").date()
            age_days = (self._today - delivered).days
            if age_days > window_days:
                reasons.append(
                    f"refund window expired: delivered {age_days} days ago (limit {window_days})"
                )
        eligible = not reasons
        return {
            "order_id": order_id,
            "eligible": eligible,
            "reasons": reasons,
            "max_refundable": cap if eligible else 0.0,
        }


def _summarize(result: Any) -> str:
    """Short, stable one-line summary for the audit log."""
    text = json.dumps(result, default=str)
    return text if len(text) <= 200 else text[:197] + "..."


def _elapsed_seconds(requested_at: str) -> float | None:
    try:
        requested = datetime.fromisoformat(requested_at)
    except ValueError:
        return None
    now = datetime.now()
    if requested.tzinfo is not None:
        now = now.astimezone()
    return round((now - requested).total_seconds(), 3)
