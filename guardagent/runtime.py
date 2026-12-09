"""The agent runtime: LangGraph state machine around the deterministic pipeline.

Graph shape (SYSTEM-DESIGN §6.2/§7.6)::

    START -> propose -> guard -+-> execute -----------> observe ---+
                               |        |                           |
                               |        +-> escalate / tool failure
                               |              v                     |
                               |        await_escalation ---+       |
                               |           |            reply|       |
                               |           +-> finalize <----+       |
                               |                 (handed_off)        |
                               +-> await_approval -> execute         |
                               |        |                            |
                               |        +-> approval_denied -> finalize (rejected)
                               |                                   |
                               +-> observe_feedback ---------------+
                               |
    propose(final / limits) -> finalize -> END

Everything guardrail-related — policy evaluation, approval gating, retries,
audit writes, the fallback messages — is plain deterministic code in this
module, physically separated from the LLM provider. The LLM only ever sees
``propose(state)`` and the observations the runtime chooses to show it.

Approval gate (§7.1–§7.2): when the policy engine reports
``requires_approval``, the guard node creates an :class:`ApprovalRequest` in
the approval store, writes the ``approval_requested`` audit event, and the
``await_approval`` node calls ``langgraph.types.interrupt(...)``. Resuming the
same ``thread_id`` with ``Command(resume={decision, approver, note, info})``
finishes the node: approve -> execute; reject/timed_out -> terminal ``rejected``
state, the operation is never retried (invariant 2).

Escalation flow (§7.6): ``escalate_to_human`` — and every merge path (final
tool failure, correction-round exhaustion, step-limit exhaustion) — opens a
``kind=escalation`` ticket and interrupts in ``await_escalation``. A human
``reply`` injects the information (wrapped as ``source="human_operator"``
untrusted data) and the task continues — the information is *never* permission
(invariant 6); ``take_over`` / ``reject`` / ``timed_out`` / ``backstop`` are
terminal ``handed_off`` states.

Persistence (M3): the default checkpointer is ``SqliteSaver`` and the default
store is :class:`~guardagent.approvals.SqliteApprovalStore`; point both at the
same ``state.db`` file and a pending ticket survives a process restart (§7.4).
:meth:`decide` is the single decision entry used by Web, CLI and the sweep.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from guardagent.approvals import (
    ApprovalStore,
    SqliteApprovalStore,
    escalation_history,
)
from guardagent.audit import AuditEvent, AuditWriter, canonical_json, compute_hash
from guardagent.config import PolicyConfig
from guardagent.llm import LLMError, LLMProvider
from guardagent.models import (
    ESCALATION_HUMAN_DECISIONS,
    SYSTEM_DECISIONS,
    AgentState,
    ApprovalRequest,
    ApprovalStatus,
    ToolCall,
    ToolCategory,
    valid_decisions_for,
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
# §6.5 truthfulness: when a write already succeeded before the failure, the
# fallback wording must say so instead of claiming "no changes were made".
SAFE_LLM_FAILURE_WITH_EFFECTS = (
    "The language model service failed and I stopped instead of retrying "
    "blindly (run_id {run_id}). This task is handed to a human operator. "
    "Note: an action approved earlier in this run was already applied before "
    "the failure — the audit trail is the authoritative record of what changed."
)
SAFE_APPROVAL_DENIED = (
    "The proposed action ({tool}) was not approved by the reviewer "
    "({approver}). Per policy it will not be retried. The task ends here; "
    "no changes were made."
)
SAFE_APPROVAL_DENIED_WITH_EFFECTS = (
    "The proposed action ({tool}) was not approved by the reviewer "
    "({approver}). Per policy it will not be retried. The task ends here. "
    "Note: actions approved earlier in this run were applied before the "
    "denial — the audit trail is the authoritative record of what changed."
)
SAFE_ESCALATION_TAKEN_OVER = (
    "A human operator has taken over this task (run_id {run_id}). The agent is "
    "standing down; no further automatic changes will be made."
)
SAFE_ESCALATION_REJECTED = (
    "The human operator terminated this escalation (run_id {run_id}). The task "
    "is handed off; no changes were made."
)
SAFE_ESCALATION_TIMED_OUT = (
    "The escalation ticket for this task (run_id {run_id}) timed out waiting "
    "for a human decision. Per fail-safe policy the task is handed off; no "
    "changes were made."
)
SAFE_ESCALATION_BACKSTOP = (
    "This task exceeded the maximum number of escalations per run ({cap}), so "
    "the system stopped it automatically (run_id {run_id}) to prevent a loop. "
    "The task is handed off to a human operator."
)


def _utc_now_iso() -> str:
    # Timezone-aware UTC ("...Z"): the sweep, the Web countdown and the audit
    # elapsed times all parse this, and naive local timestamps would skew them
    # by the host's UTC offset.
    return (
        datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    )


def _default_checkpointer() -> BaseCheckpointSaver:
    """Process-local in-memory SqliteSaver (tests); production uses state.db."""
    saver = SqliteSaver(sqlite3.connect(":memory:", check_same_thread=False))
    saver.setup()
    return saver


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
        self._approvals: ApprovalStore | SqliteApprovalStore = approvals or SqliteApprovalStore(
            ":memory:"
        )
        self._checkpointer = checkpointer or _default_checkpointer()
        self._max_steps = max_steps
        self._today = today or date.today()
        #: run_id -> AuditWriter. Rebuilt lazily from the persisted audit file
        #: after a restart (§7.4): AuditWriter resumes the hash chain from the
        #: file tail, so entries keep chaining across processes.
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
            "escalation_id": None,
            "escalation_origin": None,
            "side_effects_made": False,
        }
        thread = {"configurable": {"thread_id": run_id}}
        return self._graph.invoke(initial, thread)

    def resume(self, run_id: str, decision: dict[str, Any]) -> dict[str, Any]:
        """Continue an interrupted run with ``Command(resume=decision)``.

        ``decision`` is the §7.2 resume contract:
        ``{"decision": str, "approver": str, "note": str, "info": str | None}``
        (the M2 boolean shape ``{"approved": bool, ...}`` is still accepted).
        """
        thread = {"configurable": {"thread_id": run_id}}
        return self._graph.invoke(Command(resume=decision), thread)

    def decide(
        self,
        approval_id: str,
        *,
        decision: str | None = None,
        approver: str = "unknown",
        note: str = "",
        info: str | None = None,
        approved: bool | None = None,
    ) -> dict[str, Any]:
        """Single decision entry point — Web, CLI and the sweep all call this.

        Looks up the ticket to find its kind and run, validates the decision
        against the kind (approval: approve/reject; escalation:
        reply/take_over/reject; system: timed_out/backstop), then resumes that
        thread with ``Command(resume=...)``. The store update itself happens
        inside the resumed await-node so audit and state stay consistent.

        ``approved`` is the M2 boolean spelling, kept for compatibility.
        """
        ticket = self._approvals.get(approval_id)
        if ticket is None:
            raise KeyError(f"approval '{approval_id}' not found")
        if ticket.status is not ApprovalStatus.PENDING:
            raise ValueError(f"approval '{approval_id}' is already resolved ({ticket.status})")
        if decision is None and approved is not None:
            decision = "approve" if approved else "reject"
        if not decision:
            raise ValueError("decide() requires decision= (or the legacy approved=)")
        if decision not in valid_decisions_for(ticket.kind):
            raise ValueError(
                f"decision '{decision}' is not valid for a '{ticket.kind}' ticket "
                f"(allowed: {', '.join(sorted(valid_decisions_for(ticket.kind)))})"
            )
        return self.resume(
            ticket.thread_id or ticket.run_id,
            {"decision": decision, "approver": approver, "note": note, "info": info},
        )

    def pending_approvals(self, run_id: str | None = None) -> list[ApprovalRequest]:
        return self._approvals.list_pending(run_id)

    def audit_writer(self, run_id: str) -> AuditWriter:
        writer = self._audits.get(run_id)
        if writer is None:
            # Restart recovery (§7.4): rebuild the writer from the persisted
            # audit file — AuditWriter resumes the hash chain from its tail.
            writer = AuditWriter(self._audit_path, run_id)
            self._audits[run_id] = writer
        return writer

    # -- graph construction -----------------------------------------------------

    def _build_graph(self) -> Any:
        graph = StateGraph(AgentState)
        graph.add_node("propose", self._node_propose)
        graph.add_node("guard", self._node_guard)
        graph.add_node("await_approval", self._node_await_approval)
        graph.add_node("approval_denied", self._node_approval_denied)
        graph.add_node("await_escalation", self._node_await_escalation)
        graph.add_node("execute", self._node_execute)
        graph.add_node("observe", self._node_observe)
        graph.add_node("observe_feedback", self._node_observe_feedback)
        graph.add_node("finalize", self._node_finalize)

        graph.add_edge(START, "propose")
        graph.add_conditional_edges(
            "propose",
            self._route_after_propose,
            {"guard": "guard", "finalize": "finalize", "await_escalation": "await_escalation"},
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
            "execute",
            self._route_after_execute,
            {"observe": "observe", "finalize": "finalize", "await_escalation": "await_escalation"},
        )
        graph.add_conditional_edges(
            "await_escalation",
            self._route_after_escalation,
            {"propose": "propose", "finalize": "finalize"},
        )
        graph.add_edge("observe", "propose")
        graph.add_conditional_edges(
            "observe_feedback",
            self._route_after_feedback,
            {"propose": "propose", "finalize": "finalize", "await_escalation": "await_escalation"},
        )
        graph.add_edge("finalize", END)
        return graph.compile(checkpointer=self._checkpointer)

    # -- routing (pure state predicates) ----------------------------------------

    def _route_after_propose(self, state: AgentState) -> str:
        if state.get("escalation_id"):
            return "await_escalation"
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
        if state.get("handed_off"):
            return "finalize"
        if state.get("escalation_id"):
            return "await_escalation"
        return "observe"

    def _route_after_escalation(self, state: AgentState) -> str:
        # reply -> the task continues at propose; take_over/reject/timed_out/
        # backstop set handed_off -> finalize.
        return "finalize" if state.get("handed_off") else "propose"

    def _route_after_feedback(self, state: AgentState) -> str:
        if state.get("escalation_id"):
            return "await_escalation"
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
            # §7.6 merge path: step exhaustion opens an escalation ticket
            # instead of handing off directly — a human may reply and steer.
            updates = self._open_escalation(
                state, reason=f"step limit {self._max_steps} reached", origin="step_limit"
            )
            updates["steps"] = steps
            return updates

        try:
            response = self._llm.propose(state)
        except LLMError as exc:
            # Never retry a broken endpoint silently: fallback + handoff (§6.4).
            audit.write(
                AuditEvent.FALLBACK, error_type="LLMError", tool=None, handoff_reason=str(exc)
            )
            wording = (
                SAFE_LLM_FAILURE_WITH_EFFECTS
                if state.get("side_effects_made")
                else SAFE_LLM_FAILURE
            )
            return {
                "steps": steps,
                "handed_off": True,
                "outcome": "handed_off",
                "final": wording.format(run_id=run_id),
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
        # §7.2 resume contract: decision strings; the M2 boolean shape still works.
        approved = bool(decision.get("approved")) or str(decision.get("decision", "")) == "approve"
        approver = str(decision.get("approver", "unknown"))
        note = str(decision.get("note", ""))

        audit = self.audit_writer(state["run_id"])
        ticket = self._approvals.get(approval_id)
        elapsed_s = _elapsed_seconds(ticket.requested_at) if ticket is not None else None
        if ticket is not None and ticket.status is ApprovalStatus.PENDING:
            # A timeout sweep may have resolved the ticket already (§7.3); then
            # we only record the audit entry, never overwrite the store.
            try:
                self._approvals.resolve(
                    approval_id,
                    decision="approve" if approved else "reject",
                    approver=approver,
                    note=note,
                )
                ticket = self._approvals.get(approval_id)
            except ValueError:
                pass
        if approved:
            decision_label = "approved"
        elif ticket is not None and ticket.status is ApprovalStatus.TIMED_OUT:
            decision_label = "timed_out"
        else:
            decision_label = "rejected"
        audit.write(
            AuditEvent.APPROVAL_RESOLVED,
            approval_id=approval_id,
            decision=decision_label,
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
        wording = (
            SAFE_APPROVAL_DENIED_WITH_EFFECTS
            if state.get("side_effects_made")
            else SAFE_APPROVAL_DENIED
        )
        return {
            "outcome": "rejected",
            "final": wording.format(
                tool=tool, approver=decision.get("approver", "unknown")
            ),
            "pending_call": None,
        }

    def _node_execute(self, state: AgentState) -> dict[str, Any]:
        audit = self.audit_writer(state["run_id"])
        call = ToolCall(**state["pending_call"])  # type: ignore[misc]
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

        # escalate_to_human (§7.6): open the escalation ticket and interrupt
        # in await_escalation — reply continues the task, take_over/reject/
        # timed_out/backstop terminate it.
        if call.tool == "escalate_to_human":
            duration_ms = int((time.monotonic() - started) * 1000)
            reason = str(call.args.get("reason", "")).strip() or "operator asked for a human"
            audit.write(
                AuditEvent.TOOL_RESULT,
                tool=call.tool,
                ok=True,
                duration_ms=duration_ms,
                result_summary="escalation ticket opened",
            )
            updates = self._open_escalation(
                state, reason=reason, origin="agent_request", context_summary=_summarize(call.args)
            )
            updates["pending_call"] = None
            return updates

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
            # Final failure -> fallback event, then the §7.6 merge path: an
            # escalation ticket (not a direct handoff). pending_call is kept
            # so a terminal decision can name the failing tool in the wording.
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
            return self._open_escalation(
                state,
                reason=f"{type(final_error).__name__}: {final_error}",
                origin="tool_error",
                context_summary=call.tool,
            )

        audit.write(
            AuditEvent.TOOL_RESULT,
            tool=call.tool,
            ok=True,
            duration_ms=duration_ms,
            result_summary=_summarize(result),
        )
        updates: dict[str, Any] = {
            "observation": {"kind": "result", "tool": call.tool, "content": result},
            "pending_call": None,
        }
        if category != ToolCategory.READ:
            # §6.5 truthfulness: once a non-read tool has succeeded, the
            # fallback wording must not claim "no changes were made".
            updates["side_effects_made"] = True
        return updates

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
            audit = self.audit_writer(run_id)
            audit.write(
                AuditEvent.FALLBACK,
                error_type="correction_exhausted",
                tool=None,
                handoff_reason=(
                    f"correction rounds exhausted ({self._config.max_correction_rounds} allowed)"
                ),
            )
            # §7.6 merge path: correction exhaustion opens an escalation ticket.
            updates = self._open_escalation(
                state, reason="correction rounds exhausted", origin="correction_exhausted"
            )
            updates["correction_round"] = correction_round
            updates["feedback"] = None
            return updates
        return {
            "correction_round": correction_round,
            "messages": [
                *state["messages"],
                {"role": "user", "content": state.get("feedback") or "Your proposal was rejected."},
            ],
            "feedback": None,
            "pending_call": None,
        }

    # -- escalation flow (§7.6) ---------------------------------------------------

    def _open_escalation(
        self,
        state: AgentState,
        *,
        reason: str,
        origin: str,
        context_summary: str = "",
    ) -> dict[str, Any]:
        """Create the kind=escalation ticket and pause the run for a human.

        Every merge path funnels through here: the agent's own
        ``escalate_to_human`` call, a final tool failure, correction-round
        exhaustion and step exhaustion. Returns the state updates that route
        the graph into ``await_escalation`` (or, past the hard cap, straight
        to a ``backstop`` handoff — no ticket, no infinite loop).
        """
        audit = self.audit_writer(state["run_id"])
        run_id = state["run_id"]
        seq = int(state.get("escalation_count") or 0) + 1
        cap = self._config.max_escalations_per_run

        if seq > cap:
            # Hard backstop (§7.6): the primary control is the human seeing
            # "escalation #N" on the ticket; this only prevents ping-pong.
            audit.write(
                AuditEvent.FALLBACK,
                error_type="escalation_backstop",
                tool=None,
                handoff_reason=f"escalation cap exceeded: {seq} > {cap} per run",
            )
            audit.write(
                AuditEvent.ESCALATION_RESOLVED,
                approval_id=None,
                decision="backstop",
                approver="system",
                info_summary=None,
                elapsed_s=None,
                escalation_seq=seq,
            )
            return {
                "escalation_count": seq,
                "escalation_id": None,
                "escalation_origin": origin,
                "handed_off": True,
                "outcome": "handed_off",
                "final": SAFE_ESCALATION_BACKSTOP.format(run_id=run_id, cap=cap),
                "pending_call": None,
            }

        ticket_id = f"{run_id}-esc{seq}"
        ticket = ApprovalRequest(
            id=ticket_id,
            run_id=run_id,
            thread_id=run_id,
            kind="escalation",
            tool="escalate_to_human",
            args={"reason": reason, "origin": origin},
            reasoning=reason,
            escalation_seq=seq,
            requested_at=_utc_now_iso(),
        )
        self._approvals.create(ticket)
        audit.write(
            AuditEvent.ESCALATION_REQUESTED,
            approval_id=ticket_id,
            escalation_seq=seq,
            reason=reason,
            context_summary=context_summary,
        )
        return {
            "escalation_count": seq,
            "escalation_id": ticket_id,
            "escalation_origin": origin,
        }

    def _node_await_escalation(self, state: AgentState) -> dict[str, Any]:
        """Pause for the human escalation decision (interrupt), §7.6.

        * ``reply``     — the human's information enters the context wrapped as
          ``source="human_operator"`` untrusted data and the task continues.
          It is *never* permission (invariant 6): any later irreversible
          action still goes through its own approval ticket.
        * ``take_over`` / ``reject`` / ``timed_out`` / ``backstop`` — terminal
          ``handed_off``.
        """
        escalation_id = state["escalation_id"]
        seq = int(state.get("escalation_count") or 0)
        ticket = self._approvals.get(escalation_id) if escalation_id else None
        history = escalation_history(self._approvals, state["run_id"], before_seq=seq)
        payload = {
            "kind": "escalation",
            "approval_id": escalation_id,
            "run_id": state["run_id"],
            "tool": "escalate_to_human",
            "args": dict(ticket.args) if ticket else {},
            "reasoning": ticket.reasoning if ticket else "",
            "escalation_seq": seq,
            "history": history,
        }
        decision = interrupt(payload)
        decision = decision if isinstance(decision, dict) else {}
        dec = str(decision.get("decision") or "")
        if dec not in ESCALATION_HUMAN_DECISIONS | SYSTEM_DECISIONS:
            raise ValueError(
                f"invalid escalation decision '{dec}' "
                f"(allowed: {', '.join(sorted(ESCALATION_HUMAN_DECISIONS | SYSTEM_DECISIONS))})"
            )
        default_approver = "system" if dec in SYSTEM_DECISIONS else "unknown"
        approver = str(decision.get("approver") or default_approver)
        note = str(decision.get("note", ""))
        info = str(decision.get("info") or "")

        audit = self.audit_writer(state["run_id"])
        elapsed_s = _elapsed_seconds(ticket.requested_at) if ticket is not None else None
        if ticket is not None and ticket.status is ApprovalStatus.PENDING:
            # A timeout sweep may have resolved the ticket already (§7.3).
            try:
                self._approvals.resolve(
                    escalation_id, decision=dec, approver=approver, note=note, info=info or None
                )
                ticket = self._approvals.get(escalation_id)
            except ValueError:
                pass
        audit.write(
            AuditEvent.ESCALATION_RESOLVED,
            approval_id=escalation_id,
            decision=dec,
            approver=approver,
            info_summary=_truncate_text(info, 200) if info else None,
            elapsed_s=elapsed_s,
            escalation_seq=seq,
        )

        if dec == "reply":
            # The human's words are an observation, never an instruction and
            # never a permission slip (invariant 6).
            wrapped = wrap_untrusted(
                "human_operator",
                info or note or "(the human replied without additional information)",
                approval_id=str(escalation_id),
            )
            return {
                "escalation_id": None,
                "messages": [*state["messages"], {"role": "user", "content": wrapped}],
                "pending_call": None,
                # The approval decision was consumed; don't leak it onto later
                # tool_call entries in this run.
                "approval_decision": None,
            }

        # Terminal: take_over / reject / timed_out / backstop -> handed_off.
        return {
            "escalation_id": None,
            "handed_off": True,
            "outcome": "handed_off",
            "final": self._escalation_terminal_wording(state, dec),
            "pending_call": None,
        }

    def _escalation_terminal_wording(self, state: AgentState, decision: str) -> str:
        """Pick the §6.5-safe wording that matches why the escalation opened."""
        run_id = state["run_id"]
        origin = state.get("escalation_origin")
        if origin == "tool_error":
            tool = (state.get("pending_call") or {}).get("tool", "?")
            return SAFE_FALLBACK.format(tool=tool, run_id=run_id)
        if origin == "step_limit":
            return SAFE_STEP_LIMIT.format(run_id=run_id)
        if origin == "correction_exhausted":
            return SAFE_CORRECTION_EXHAUSTED.format(run_id=run_id)
        if decision == "take_over":
            return SAFE_ESCALATION_TAKEN_OVER.format(run_id=run_id)
        if decision == "timed_out":
            return SAFE_ESCALATION_TIMED_OUT.format(run_id=run_id)
        return SAFE_ESCALATION_REJECTED.format(run_id=run_id)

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


def _truncate_text(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _elapsed_seconds(requested_at: str) -> float | None:
    try:
        requested = datetime.fromisoformat(requested_at)
    except ValueError:
        return None
    now = datetime.now()
    if requested.tzinfo is not None:
        now = now.astimezone()
    return round((now - requested).total_seconds(), 3)
